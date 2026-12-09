// metal-cpp emits its private-implementation symbols (NS::Private::*,
// MTL::Private::*, MTL::CreateSystemDefaultDevice, ...) only in the one TU that
// defines these macros before including the headers. Keeping it in libGPU makes
// those symbols available to every target that links the GPU runtime (sql,
// run-sql, mlir-db-opt, ...), instead of relying on a single tool's main.
#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>
