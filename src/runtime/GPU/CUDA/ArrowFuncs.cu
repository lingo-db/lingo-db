
// CUDA device implementations of ArrowColumnBuilder functions.
// cudaName prefix: "cuda_arrow" (matches alternative_prefix::cuda("cuda_arrow") annotation on ArrowColumnBuilder)
// Signatures mirror the CPU runtime: the builder is opaque (i8 ref in MLIR). On the GPU it is a
// GpuResultCursor: one column of one row of a GpuResultTable (see ResultTable.cuh).

#include "lingodb/runtime/GPU/CUDA/ResultTable.cuh"
#include "lingodb/runtime/GPU/gpu_rt_compat.h"

extern "C" __device__ void* _mlir_ciface_cuda_arrow_create(void* typeDescr) {
   return nullptr;
}

extern "C" __device__ void _mlir_ciface_cuda_arrow_addFixedSized(void* cursor, bool isValid, void* value) {
   cudaRT::resultSetFixed(reinterpret_cast<cudaRT::GpuResultCursor*>(cursor), isValid, reinterpret_cast<uint8_t*>(value));
}

extern "C" __device__ void _mlir_ciface_cuda_arrow_addBool(void* cursor, bool isValid, bool value) {
   cudaRT::resultSetBool(reinterpret_cast<cudaRT::GpuResultCursor*>(cursor), isValid, value);
}

// The VarLen32 is stored as is; the finish copies the bytes of a long string.
extern "C" __device__ void _mlir_ciface_cuda_arrow_addBinary(void* cursor, bool isValid, __int128 varlenRaw) {
   cudaRT::resultSetString(reinterpret_cast<cudaRT::GpuResultCursor*>(cursor), isValid, varlenRaw);
}

extern "C" __device__ void* _mlir_ciface_cuda_arrow_finish(void* builder) {
   return nullptr;
}
