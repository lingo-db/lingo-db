#ifndef LINGODB_RUNTIME_GPU_METAL_DEVICERUNTIMETYPES_H
#define LINGODB_RUNTIME_GPU_METAL_DEVICERUNTIMETYPES_H

// MSL mirrors of the CPU runtime types the Metal-JIT'd device code names as
// `runtime::VarLen32` / `runtime::Buffer` (see MetalCEmitter's type printer).
// Included by BOTH the JIT device preamble (MetalCBackend.cpp,
// writeMetalDevicePreamble) and the precompiled runtime .metal files
// (StringFuncs.metal, ArrowFuncs.metal): the two compilations only meet at
// metallib link time, and the C++-mangled AIR symbols only match if both use
// this one definition.
//
// VarLen32 differences from the CUDA/CPU original (runtime/helpers.h) forced
// by MSL:
//  - no unions / __int128: fixed members {len, first4, last8}. The inline
//    bytes of a short string (len <= 12) are always concat(first4, last8),
//    normalized exactly like the CUDA constructors (len <= 8 zero-padded,
//    8 < len <= 12 stored so last8's low bytes are bytes[4..len)).
//  - address spaces: a long string (len > 12) stores a tagged 64-bit address
//    in last8, (addr << 2) | storageClass, like the CPU layout. Storage class
//    0 (GLOBAL) = a `device` address (Arrow column data / device heap).
//    Metal adds storage class 1 = a `constant` address, used for query
//    string literals > 12 bytes (MSL has no string literals; MetalCEmitter
//    materializes them as program-scope `constant` byte arrays). byteAt()
//    dispatches on the tag so string functions never cast across address
//    spaces.

#ifdef __METAL_VERSION__

namespace runtime {

// alignas(16): the CPU/CUDA VarLen32 carries an __int128 in its union, so every
// aggregate containing one uses 16-byte alignment there. Host-side lowering
// (util::SizeOfOp) computes row strides/byte lengths from that layout — without
// this, an MSL tuple {i8,i64,i32,VarLen32} is 40 bytes vs. the host's 48, and
// device code indexing a host-sized buffer reads garbage rows (found as the
// q2.1 ORDER BY hang: kernel_11 fed garbage lens into addBinary's copy loop).
struct alignas(16) VarLen32 {
   uint32_t len;
   uint32_t first4;
   uint64_t last8;

   VarLen32() : len(0), first4(0xffffffffu), last8(0) {}
   // Raw-field constructor (MetalCEmitter, short string literals): first4/last8
   // carry the already-normalized inline bytes.
   VarLen32(uint32_t l, uint32_t f4, uint64_t l8) : len(l), first4(f4), last8(l8) {}
   VarLen32(device const uint8_t* ptr, uint32_t l) { initFrom(ptr, l, 0); }
   VarLen32(constant const uint8_t* ptr, uint32_t l) { initFrom(ptr, l, 1); }
   // Thread-space source (e.g. fromChar's stack bytes): only valid for short
   // strings — a thread address must never be persisted into the tagged form.
   VarLen32(thread const uint8_t* ptr, uint32_t l) { initFrom(ptr, l, 0); }

   uint32_t getLen() const { return len; }
   bool isShort() const { return len <= 12; }
   bool isInvalid() const { return first4 == 0xffffffffu && len == 0; }
   // Inline byte i of a short string (bytes = concat(first4, last8)).
   uint8_t inlineByte(uint32_t i) const {
      return i < 4 ? static_cast<uint8_t>(first4 >> (8 * i)) : static_cast<uint8_t>(last8 >> (8 * (i - 4)));
   }
   device const uint8_t* devPtr() const {
      return reinterpret_cast<device const uint8_t*>(static_cast<uintptr_t>(last8 >> 2));
   }
   constant const uint8_t* constPtr() const {
      return reinterpret_cast<constant const uint8_t*>(static_cast<uintptr_t>(last8 >> 2));
   }
   // Byte i regardless of representation; the per-byte tag branch is fine for
   // the short strings queries actually compare/hash.
   uint8_t byteAt(uint32_t i) const {
      if (isShort()) return inlineByte(i);
      if ((last8 & 3) == 1) return constPtr()[i];
      return devPtr()[i];
   }

   private:
   template <typename PtrT>
   void initFrom(PtrT ptr, uint32_t l, uint64_t storageTag) {
      len = l;
      if (l > 12) {
         first4 = static_cast<uint32_t>(ptr[0]) | (static_cast<uint32_t>(ptr[1]) << 8) |
            (static_cast<uint32_t>(ptr[2]) << 16) | (static_cast<uint32_t>(ptr[3]) << 24);
         last8 = (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&ptr[0])) << 2) | storageTag;
      } else if (l > 8) {
         first4 = static_cast<uint32_t>(ptr[0]) | (static_cast<uint32_t>(ptr[1]) << 8) |
            (static_cast<uint32_t>(ptr[2]) << 16) | (static_cast<uint32_t>(ptr[3]) << 24);
         uint64_t x = 0;
         for (uint32_t i = 4; i < l; i++) x |= static_cast<uint64_t>(ptr[i]) << (8 * (i - 4));
         last8 = x;
      } else {
         uint64_t v = 0;
         for (uint32_t i = 0; i < l; i++) v |= static_cast<uint64_t>(ptr[i]) << (8 * i);
         first4 = static_cast<uint32_t>(v);
         last8 = v >> 32;
      }
   }
};

// MSL mirror of runtime::Buffer (runtime/Buffer.h): {numElements, ptr}. Used by
// the emitted sorted-view scan (util.buffer_* ops).
struct Buffer {
   uint64_t numElements;
   device uint8_t* ptr;
};

} // namespace runtime

#endif // __METAL_VERSION__
#endif // LINGODB_RUNTIME_GPU_METAL_DEVICERUNTIMETYPES_H
