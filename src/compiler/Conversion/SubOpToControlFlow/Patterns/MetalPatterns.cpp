// The Metal backend's own lowering patterns, registered before the generic GPU patterns (see
// cmake/GpuBackendMETAL.cmake). None: metalRT implements the cudaRT device-function contract, and
// what the generic patterns emit differently for it is described by its target header
// (lingodb/runtime/GPU/METAL/GpuTarget.h). Thread-position builtins and threadgroup arrays that MSL
// only provides at kernel scope are appended to the runtime calls by MetalCEmitter.
#include "../Patterns.h"

void lingodb::compiler::subop_to_cf::populateBackendPatternsGPU(PatternRegistrar& patterns) {}
