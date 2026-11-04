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
