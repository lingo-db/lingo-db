#include <metal_stdlib>

#include "lingodb/runtime/GPU/METAL/DeviceRuntimeTypes.h"

using namespace metal;

// Metal port of the CUDA device string runtime (StringFuncs.cu). Plain C++
// linkage: the JIT'd kernels call these through `extern` declarations the
// MetalCEmitter auto-generates for the GPU module's func.func decls
// (_mlir_ciface_<name>), and the C++-mangled AIR symbols match because both
// sides spell the parameter type runtime::VarLen32 (DeviceRuntimeTypes.h).
//
// All byte access goes through VarLen32::byteAt, which dispatches short/
// device/constant representations — no cross-address-space casts.

using runtime::VarLen32;

// Three-way byte-wise comparison, memcmp semantics like CUDA's varlen_cmp.
static int varlenCmp(VarLen32 x, VarLen32 y) {
   const uint32_t minLen = x.getLen() < y.getLen() ? x.getLen() : y.getLen();
   for (uint32_t i = 0; i < minLen; i++) {
      const uint8_t xb = x.byteAt(i);
      const uint8_t yb = y.byteAt(i);
      if (xb < yb) return -1;
      if (xb > yb) return 1;
   }
   if (x.getLen() < y.getLen()) return -1;
   if (x.getLen() > y.getLen()) return 1;
   return 0;
}

bool _mlir_ciface_runtime_compareEq(VarLen32 x, VarLen32 y) {
   if (x.getLen() != y.getLen()) return false;
   // Short strings are normalized inline — compare the 16 raw bytes directly.
   if (x.isShort()) return x.first4 == y.first4 && x.last8 == y.last8;
   if (x.first4 != y.first4) return false;
   for (uint32_t i = 4; i < x.getLen(); i++)
      if (x.byteAt(i) != y.byteAt(i)) return false;
   return true;
}

bool _mlir_ciface_runtime_compareNEq(VarLen32 x, VarLen32 y) {
   return !_mlir_ciface_runtime_compareEq(x, y);
}

bool _mlir_ciface_runtime_compareLt(VarLen32 x, VarLen32 y) {
   return varlenCmp(x, y) < 0;
}

bool _mlir_ciface_runtime_compareLte(VarLen32 x, VarLen32 y) {
   return varlenCmp(x, y) <= 0;
}

bool _mlir_ciface_runtime_compareGt(VarLen32 x, VarLen32 y) {
   return varlenCmp(x, y) > 0;
}

bool _mlir_ciface_runtime_compareGte(VarLen32 x, VarLen32 y) {
   return varlenCmp(x, y) >= 0;
}

// FNV-1a like the CUDA device version. Intentionally NOT the CPU's xxHash64:
// device string hashes never mix with host-computed ones (group-by build and
// probe both run on-device; the util.VarLenTryCheapHash fast path for
// len < 13 hashes raw bytes inline and is likewise device-only).
int64_t hashVarLenData(VarLen32 x) {
   uint64_t hash = 14695981039346656037ull;
   const uint32_t len = x.getLen();
   for (uint32_t i = 0; i < len; i++) {
      hash ^= static_cast<uint64_t>(x.byteAt(i));
      hash *= 1099511628211ull;
   }
   return static_cast<int64_t>(hash);
}

// StringRuntime::fromChar — build a short inline VarLen32 from a UTF-8
// codepoint packed into the low bytes of `val` (mirrors CUDA/CPU). Parameter is
// int32_t (not uint32_t like CUDA): the generated declaration comes from an MLIR
// i32 and mangles as int (..i); MSL has no extern "C", so the definition must
// match that mangling exactly or the metallib link fails (seen on TPC-H q1).
VarLen32 _mlir_ciface_runtime_fromChar(int32_t signedVal) {
   const uint32_t val = static_cast<uint32_t>(signedVal);
   thread uint8_t data[4];
   data[0] = static_cast<uint8_t>(val);
   data[1] = static_cast<uint8_t>(val >> 8);
   data[2] = static_cast<uint8_t>(val >> 16);
   data[3] = static_cast<uint8_t>(val >> 24);
   uint32_t len;
   if ((val & (1u << 7)) == 0) {
      len = 1;
   } else if ((val & (1u << 5)) == 0) {
      len = 2;
   } else if ((val & (1u << 4)) == 0) {
      len = 3;
   } else {
      len = 4;
   }
   return VarLen32(data, len); // <= 4 bytes => inline
}

// --- LIKE decomposition helpers (startsWith/endsWith/findMatch/...), ported from
// StringFuncs.cu. All byte access via byteAt() (address-space safe). int64_t
// positions (not size_t): the generated declarations use MLIR i64 -> long (..l).

// Byte-wise substring search: first index >= from at which `needle` occurs in
// `hay`, or -1.
static int64_t varlenFind(VarLen32 hay, VarLen32 needle, int64_t from) {
   const int64_t hayLen = hay.getLen(), needleLen = needle.getLen();
   if (needleLen == 0) return from <= hayLen ? from : -1;
   if (from > hayLen || needleLen > hayLen) return -1;
   for (int64_t i = from; i + needleLen <= hayLen; i++) {
      int64_t j = 0;
      while (j < needleLen && hay.byteAt(i + j) == needle.byteAt(j)) j++;
      if (j == needleLen) return i;
   }
   return -1;
}

bool _mlir_ciface_runtime_startsWith(VarLen32 str, VarLen32 sub) {
   const uint32_t sl = str.getLen(), bl = sub.getLen();
   if (sl < bl) return false;
   for (uint32_t i = 0; i < bl; i++)
      if (str.byteAt(i) != sub.byteAt(i)) return false;
   return true;
}

bool _mlir_ciface_runtime_endsWith(VarLen32 str, VarLen32 sub) {
   const uint32_t sl = str.getLen(), bl = sub.getLen();
   if (sl < bl) return false;
   for (uint32_t i = 0; i < bl; i++)
      if (str.byteAt(sl - bl + i) != sub.byteAt(i)) return false;
   return true;
}

// Mirror StringRuntime::findMatch: search needle in [start,end); return
// found+needleLen, else invalidPos (0x8000...0, same bit pattern as CPU/CUDA).
int64_t _mlir_ciface_runtime_findMatch(VarLen32 str, VarLen32 needle, int64_t start, int64_t end) {
   const int64_t invalidPos = static_cast<int64_t>(0x8000000000000000ull);
   const int64_t needleLen = needle.getLen();
   if (start < 0) return invalidPos; // covers invalidPos propagated as start (CUDA: start >= invalidPos unsigned)
   if (start + needleLen > end) return invalidPos;
   const int64_t found = varlenFind(str, needle, start);
   if (found < 0 || found + needleLen > end) return invalidPos;
   return found + needleLen;
}

int64_t _mlir_ciface_runtime_findNext(VarLen32 str, VarLen32 needle, int64_t start) {
   const int64_t invalidPos = static_cast<int64_t>(0x8000000000000000ull);
   if (start < 0) return invalidPos;
   const int64_t found = varlenFind(str, needle, start);
   return found < 0 ? invalidPos : found;
}

// Mirror StringRuntime.cpp's charIndexToByteIndex: walk bytes counting only
// UTF-8 lead bytes (continuation bytes have top bits 10); return the byte
// offset of the char at `charIndex` (or byteLen if past the end).
static uint32_t varlenCharIndexToByteIndex(VarLen32 str, int64_t charIndex, uint32_t knownByteIndex, int64_t knownCharIndex) {
   const uint32_t byteLen = str.getLen();
   for (; knownByteIndex < byteLen; knownByteIndex++) {
      if ((str.byteAt(knownByteIndex) >> 6) != 2) { // not a continuation byte
         if (knownCharIndex == charIndex) return knownByteIndex;
         knownCharIndex++;
      }
   }
   return knownByteIndex; // byteLen
}

// StringRuntime::substr (SQL substring(str FROM `from` FOR `len`)); `from` is
// 1-based, illegal indices count toward the length, matching the CPU impl. A
// <=12B result is inlined; a longer one points into the source string's buffer
// with the SAME storage tag (device or constant), which outlives the result.
VarLen32 _mlir_ciface_runtime_substr(VarLen32 str, int64_t from, int64_t len) {
   const int64_t legalizedLength = len > 0 ? len : 0;
   const int64_t legalizedFrom = from > 1 ? from : 1;
   const int64_t legalizedTo = (from + legalizedLength) > legalizedFrom ? (from + legalizedLength) : legalizedFrom;
   const uint32_t byteFrom = varlenCharIndexToByteIndex(str, legalizedFrom - 1, 0, 0);
   const uint32_t byteTo = varlenCharIndexToByteIndex(str, legalizedTo - 1, byteFrom, legalizedFrom - 1);
   const uint32_t outLen = byteTo - byteFrom;
   if (outLen <= 12) {
      thread uint8_t buf[12];
      for (uint32_t i = 0; i < outLen; i++) buf[i] = str.byteAt(byteFrom + i);
      return VarLen32(buf, outLen); // inlined
   }
   // outLen > 12 implies the source is long too (byteTo <= source byteLen).
   if ((str.last8 & 3) == 1) return VarLen32(str.constPtr() + byteFrom, outLen);
   return VarLen32(str.devPtr() + byteFrom, outLen);
}

device int8_t* _mlir_ciface_deviceHeapAlloc(device int8_t* heapArg, int64_t numBytes);

// toUpper/toLower/concat build NEW strings, so a >12B result needs persistent storage: it is
// bump-allocated from the device heap (MetalCEmitter appends the kernel's __mtl_heap as the
// trailing arg; CUDA uses its global heapAlloc). ASCII-only case mapping, like CUDA and the CPU.
static VarLen32 varlenMapCase(VarLen32 str, bool upper, device int8_t* heap) {
   const uint32_t len = str.getLen();
   auto mapByte = [upper](uint8_t c) -> uint8_t {
      if (upper) return (c >= 'a' && c <= 'z') ? c - 'a' + 'A' : c;
      return (c >= 'A' && c <= 'Z') ? c - 'A' + 'a' : c;
   };
   if (len <= 12) {
      thread uint8_t buf[12];
      for (uint32_t i = 0; i < len; i++) buf[i] = mapByte(str.byteAt(i));
      return VarLen32(buf, len);
   }
   device uint8_t* copied = reinterpret_cast<device uint8_t*>(_mlir_ciface_deviceHeapAlloc(heap, len));
   for (uint32_t i = 0; i < len; i++) copied[i] = mapByte(str.byteAt(i));
   return VarLen32(copied, len);
}
VarLen32 _mlir_ciface_runtime_toUpper(VarLen32 str, device int8_t* heap) {
   return varlenMapCase(str, true, heap);
}
VarLen32 _mlir_ciface_runtime_toLower(VarLen32 str, device int8_t* heap) {
   return varlenMapCase(str, false, heap);
}
VarLen32 _mlir_ciface_runtime_concat(VarLen32 a, VarLen32 b, device int8_t* heap) {
   const uint32_t aLen = a.getLen();
   const uint32_t totalLen = aLen + b.getLen();
   if (totalLen <= 12) {
      thread uint8_t buf[12];
      for (uint32_t i = 0; i < aLen; i++) buf[i] = a.byteAt(i);
      for (uint32_t i = aLen; i < totalLen; i++) buf[i] = b.byteAt(i - aLen);
      return VarLen32(buf, totalLen);
   }
   device uint8_t* copied = reinterpret_cast<device uint8_t*>(_mlir_ciface_deviceHeapAlloc(heap, totalLen));
   for (uint32_t i = 0; i < aLen; i++) copied[i] = a.byteAt(i);
   for (uint32_t i = aLen; i < totalLen; i++) copied[i] = b.byteAt(i - aLen);
   return VarLen32(copied, totalLen);
}

// StringRuntime::promoteToGlobal: on the GPU every VarLen32 is either inlined
// (<=12B) or already points at persistent device/constant storage — there is no
// refcounted transient heap — so promotion is the identity (same as CUDA).
VarLen32 _mlir_ciface_runtime_promoteToGlobal(VarLen32 str) {
   return str;
}

// StringRuntime::cleanupUse = decRefCount: no-op on the GPU.
void _mlir_ciface_runtime_cleanupUse(VarLen32 str) {
}
