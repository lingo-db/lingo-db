#include <metal_stdlib>
#include <metal_atomic>
#include <metal_simdgroup>

#include "lingodb/runtime/GPU/METAL/DeviceAccess.h"
#include "lingodb/runtime/GPU/METAL/DeviceRuntimeTypes.h"
#include "lingodb/runtime/GPU/METAL/GpuColumnBuilder.h"
#include "lingodb/runtime/GPU/METAL/locking.h"

using namespace metal;
using metalRT::GpuColumnBuilder;

namespace metalRT {

__attribute__((always_inline)) void GpuColumnBuilder::lockRow() device {
   if (simd_is_first()) acquire_lock(valuesOrOffsets.getLock());
}

__attribute__((always_inline)) void GpuColumnBuilder::unlockRow() device {
   if (simd_is_first()) release_lock(valuesOrOffsets.getLock());
}

__attribute__((always_inline)) void GpuColumnBuilder::appendFixed(bool valid, device int8_t* value) device {
   const int32_t rank = static_cast<int32_t>(simd_prefix_exclusive_sum(1u));
   const int32_t numWriters = static_cast<int32_t>(simd_sum(1u));
   device uint8_t* values = nullptr;
   device uint8_t* validity = nullptr;
   if (simd_is_first()) {
      values = valuesOrOffsets.insert(numWriters);
      validity = validityBytes.insert(numWriters);
   }
   values = simdBroadcastFirst(values);
   validity = simdBroadcastFirst(validity);

   device uint8_t* slot = &values[rank * byteWidth];
   for (int32_t i = 0; i < byteWidth; i++) slot[i] = valid ? reinterpret_cast<device uint8_t*>(value)[i] : 0;
   validity[rank] = valid ? 1 : 0;
}

__attribute__((always_inline)) void GpuColumnBuilder::appendBool(bool valid, bool value) device {
   const int32_t rank = static_cast<int32_t>(simd_prefix_exclusive_sum(1u));
   const int32_t numWriters = static_cast<int32_t>(simd_sum(1u));
   device uint8_t* values = nullptr;
   device uint8_t* validity = nullptr;
   if (simd_is_first()) {
      values = valuesOrOffsets.insert(numWriters);
      validity = validityBytes.insert(numWriters);
   }
   values = simdBroadcastFirst(values);
   validity = simdBroadcastFirst(validity);

   values[rank] = valid && value ? 1 : 0;
   validity[rank] = valid ? 1 : 0;
}

__attribute__((always_inline)) void GpuColumnBuilder::appendVariable(bool valid, runtime::VarLen32 value) device {
   const uint32_t len = valid ? value.getLen() : 0; // a null still takes a row, with no bytes
   const int32_t rank = static_cast<int32_t>(simd_prefix_exclusive_sum(1u));
   const int32_t numWriters = static_cast<int32_t>(simd_sum(1u));
   const uint32_t prefix = simd_prefix_exclusive_sum(len);
   const uint32_t total = simd_sum(len);

   device uint8_t* data = nullptr;
   device uint8_t* offsets = nullptr;
   device uint8_t* validity = nullptr;
   int32_t firstOffset = 0;
   if (simd_is_first()) {
      firstOffset = coherentPtr(&varLenData)->getLen();
      data = total > 0 ? varLenData.insert(static_cast<int32_t>(total)) : nullptr;
      offsets = valuesOrOffsets.insert(numWriters);
      validity = validityBytes.insert(numWriters);
   }
   data = simdBroadcastFirst(data);
   offsets = simdBroadcastFirst(offsets);
   validity = simdBroadcastFirst(validity);
   firstOffset = static_cast<int32_t>(simd_broadcast_first(static_cast<uint32_t>(firstOffset)));

   reinterpret_cast<device int32_t*>(offsets)[rank] = firstOffset + static_cast<int32_t>(prefix);
   validity[rank] = valid ? 1 : 0;
   device uint8_t* dst = data + prefix;
   // A long string in device memory is one wide copy; short strings live in the VarLen32 itself and
   // query literals in constant memory.
   if (!value.isShort() && (value.last8 & 3) != 1) {
      copyBytesWide(dst, value.devPtr(), len);
   } else {
      for (uint32_t i = 0; i < len; i++) dst[i] = value.byteAt(i);
   }
}

} // namespace metalRT

// The result-table appends of the shared lowering (ResultTable.cpp), called around each row as
// lockGpuResultRow(first column), cuda_arrow_add*(column) for every column, unlockGpuResultRow.
void _mlir_ciface_lockGpuResultRow(device int8_t* firstBuilder) {
   reinterpret_cast<device GpuColumnBuilder*>(firstBuilder)->lockRow();
}
void _mlir_ciface_unlockGpuResultRow(device int8_t* firstBuilder) {
   reinterpret_cast<device GpuColumnBuilder*>(firstBuilder)->unlockRow();
}
// `value` points into the kernel's alloca scratch (device memory, see MetalCEmitter).
void _mlir_ciface_cuda_arrow_addFixedSized(device int8_t* builder, bool valid, device int8_t* value) {
   reinterpret_cast<device GpuColumnBuilder*>(builder)->appendFixed(valid, value);
}
void _mlir_ciface_cuda_arrow_addBinary(device int8_t* builder, bool valid, runtime::VarLen32 value) {
   reinterpret_cast<device GpuColumnBuilder*>(builder)->appendVariable(valid, value);
}
void _mlir_ciface_cuda_arrow_addBool(device int8_t* builder, bool valid, bool value) {
   reinterpret_cast<device GpuColumnBuilder*>(builder)->appendBool(valid, value);
}
