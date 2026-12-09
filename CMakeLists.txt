cmake_minimum_required(VERSION 3.13.4)
if (POLICY CMP0116)
    cmake_policy(SET CMP0116 OLD)
endif ()
project(lingodb LANGUAGES CXX C)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_STANDARD 20 CACHE STRING "C++ standard to conform to")
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-O3 -g -DTRACER")

if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # Silence warning about default label in switch which covers all enumeration values (false positive)
    add_compile_options(-Wno-covered-switch-default)
    # Silence warning about dangling assignment in GSL (false positive)
    add_compile_options(-Wno-dangling-assignment-gsl)
endif ()

# Define ASAN build type if not already set
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the type of build." FORCE)
endif ()

# Add custom ASAN build type
set(CMAKE_CXX_FLAGS_ASAN "-fsanitize=address -fno-omit-frame-pointer -g -O1 -DASAN_ACTIVE")
set(CMAKE_C_FLAGS_ASAN "-fsanitize=address -fno-omit-frame-pointer -g -O1 -DASAN_ACTIVE")
set(CMAKE_EXE_LINKER_FLAGS_ASAN "-fsanitize=address")
# Apply the flags if the build type is ASAN
if (CMAKE_BUILD_TYPE STREQUAL "ASAN")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_ASAN}")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${CMAKE_C_FLAGS_ASAN}")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${CMAKE_EXE_LINKER_FLAGS_ASAN}")
endif ()

include(FindZLIB)
message("Using ZLIB: ${ZLIB_INCLUDE_DIRS}")
message("Using Python3: ${Python3_EXECUTABLE}")

# Docker images and Python wheels use the baseline Arrow major. Also accept
# explicitly supported newer majors for rolling dependencies such as Homebrew.
set(LINGODB_ARROW_BASELINE_MAJOR 24)
set(LINGODB_ARROW_ADDITIONAL_MAJORS 26)
set(LINGODB_ARROW_SUPPORTED_MAJORS ${LINGODB_ARROW_BASELINE_MAJOR} ${LINGODB_ARROW_ADDITIONAL_MAJORS})

# Arrow's package version check rejects other majors, so check our allowlist
# after discovery instead of passing the baseline to find_package.
find_package(Arrow CONFIG REQUIRED)
string(REGEX MATCH "^[0-9]+" LINGODB_ARROW_MAJOR "${ARROW_VERSION}")
if (NOT LINGODB_ARROW_MAJOR IN_LIST LINGODB_ARROW_SUPPORTED_MAJORS)
    message(FATAL_ERROR "Unsupported Arrow version ${ARROW_VERSION}. Supported majors: ${LINGODB_ARROW_SUPPORTED_MAJORS}")
endif ()
# Never combine Arrow and ArrowCompute from different releases.
find_package(ArrowCompute ${ARROW_VERSION} EXACT CONFIG REQUIRED)
option(ENABLE_GPU_BACKEND "enable GPU backend" OFF)
# Which vendor the GPU backend targets. The device sources under runtime/GPU/CUDA
# are shared: they are written in CUDA spelling and compiled either by a real CUDA
# toolchain, or as HIP via the gpu_rt_compat.h alias shim. Everything vendor-specific
# (which language CMake enables, which MLIR target libs get linked, NVVM vs ROCDL in
# the JIT pipeline, sm_NN vs gfxNNN, the 32- vs 64-lane warp width the compiler
# partitions by) keys off LINGODB_GPU_TARGET / the LINGODB_GPU_CUDA define.
#
# AUTO picks HIP when a ROCm install is visible, else CUDA.
#
# Any other target is a GPU backend that brings its own device runtime and execution backend. It
# describes itself in cmake/GpuBackend<TARGET>.cmake, which is included here and sets:
#   LINGODB_GPU_DEFS                       - the GPU defines (GPU_ENABLED=1, CUDA_GPU_ENABLED=0, ...)
#   LINGODB_GPU_BACKEND_RUNTIME_SOURCES    - host sources added to the GPU runtime library
#   LINGODB_GPU_BACKEND_RUNTIME_LIBS       - libraries the GPU runtime library links
#   LINGODB_GPU_BACKEND_EXECUTION_SOURCES  - sources added to the execution library (runner),
#                                            among them its createGPUBackend()
#   LINGODB_GPU_BACKEND_RT_HEADERS         - its host runtime headers (relative to include/lingodb/runtime)
#                                            whose functions generated code calls (gen_rt_def); it
#                                            implements every DeviceMemoryFuncs (GPU/DeviceRTWrapper.h)
#   LINGODB_GPU_BACKEND_LOWERING_SOURCES   - sources added to the SubOp lowering, among them its
#                                            populateBackendPatternsGPU (SubOpToControlFlow/Patterns.h)
#   LINGODB_GPU_BACKEND_MLIR_LIBS          - MLIR libraries the compiler links
#   LINGODB_GPU_BACKEND_DEPENDENCIES       - targets the GPU runtime and runner depend on
# and may define lingodb_gpu_backend_targets(), called once all libraries exist (for the backend's
# own tools or build steps).
set(LINGODB_GPU_TARGET "AUTO" CACHE STRING "GPU vendor for the GPU backend: AUTO, CUDA, HIP, or a backend with a cmake/GpuBackend<TARGET>.cmake")
set_property(CACHE LINGODB_GPU_TARGET PROPERTY STRINGS "AUTO;CUDA;HIP")
if (ENABLE_GPU_BACKEND)
    if (LINGODB_GPU_TARGET STREQUAL "AUTO")
        if (DEFINED ENV{ROCM_PATH})
            set(_rocm_probe "$ENV{ROCM_PATH}")
        else ()
            set(_rocm_probe "/opt/rocm")
        endif ()
        if (IS_DIRECTORY "${_rocm_probe}")
            set(LINGODB_GPU_TARGET "HIP")
        else ()
            set(LINGODB_GPU_TARGET "CUDA")
        endif ()
        message(STATUS "LINGODB_GPU_TARGET=AUTO resolved to ${LINGODB_GPU_TARGET}")
    endif ()

    if (LINGODB_GPU_TARGET STREQUAL "CUDA")
        enable_language(CUDA)
        # Selects the CUDA side of gpu_rt_compat.h (real cuda_runtime.h, 32-lane
        # masks) and of every `#ifdef LINGODB_GPU_CUDA` in the host sources. Global
        # rather than per-target: the compiler-side warp partitioning in
        # SubOpToControlFlow.cpp has to agree with the device runtime, and it lives
        # in a different subdirectory than the GPU code.
        add_compile_definitions(LINGODB_GPU_CUDA=1)
    elseif (LINGODB_GPU_TARGET STREQUAL "HIP")
        # AMD/ROCm target: the GPU device sources are compiled as HIP.
        enable_language(HIP)
    elseif (EXISTS "${PROJECT_SOURCE_DIR}/cmake/GpuBackend${LINGODB_GPU_TARGET}.cmake")
        include("${PROJECT_SOURCE_DIR}/cmake/GpuBackend${LINGODB_GPU_TARGET}.cmake")
        set(LINGODB_GPU_BACKEND_PLUGGED ON)
    else ()
        message(FATAL_ERROR "LINGODB_GPU_TARGET must be AUTO, CUDA, HIP or a GPU backend with a "
                "cmake/GpuBackend<TARGET>.cmake (got '${LINGODB_GPU_TARGET}', no cmake/GpuBackend${LINGODB_GPU_TARGET}.cmake)")
    endif ()
    message(STATUS "GPU backend enabled, targeting ${LINGODB_GPU_TARGET}")
endif (ENABLE_GPU_BACKEND)
# The backend defines every GPU-aware source sees, derived from LINGODB_GPU_TARGET in this one place
# so the directories cannot drift apart:
#   GPU_ENABLED       - a GPU backend is built at all
#   CUDA_GPU_ENABLED  - the cudaRT device runtime (runtime/GPU/CUDA) is built: CUDA and HIP
#   METAL_GPU_ENABLED - the Metal device runtime is built (set by its cmake/GpuBackendMETAL.cmake)
# LINGODB_GPU_CUDA (above) separately selects real CUDA over HIP within the cudaRT runtime.
# LINGODB_GPU_CUDART: the cudaRT runtime (runtime/GPU/CUDA) and its JIT backend are built.
if (ENABLE_GPU_BACKEND AND LINGODB_GPU_BACKEND_PLUGGED)
    set(LINGODB_GPU_CUDART OFF)
    if (NOT DEFINED LINGODB_GPU_DEFS)
        message(FATAL_ERROR "cmake/GpuBackend${LINGODB_GPU_TARGET}.cmake must set LINGODB_GPU_DEFS")
    endif ()
elseif (ENABLE_GPU_BACKEND)
    set(LINGODB_GPU_CUDART ON)
    set(LINGODB_GPU_DEFS GPU_ENABLED=1 CUDA_GPU_ENABLED=1 METAL_GPU_ENABLED=0)
else ()
    set(LINGODB_GPU_CUDART OFF)
    set(LINGODB_GPU_DEFS GPU_ENABLED=0 CUDA_GPU_ENABLED=0 METAL_GPU_ENABLED=0)
endif ()
# Applies LINGODB_GPU_DEFS to a target. add_mlir_*_library compiles into the obj.<name> object
# library, so a define on <name> alone does not reach the sources; apply it to both.
function(lingodb_apply_gpu_defs target visibility)
    target_compile_definitions(${target} ${visibility} ${LINGODB_GPU_DEFS})
    if (TARGET obj.${target})
        target_compile_definitions(obj.${target} ${visibility} ${LINGODB_GPU_DEFS})
    endif ()
endfunction()
option(ENABLE_BASELINE_BACKEND "enable tpde baseline backend" OFF)
option(ENABLE_TESTS "enable tests" ON)
option(ENABLE_MIMALLOC "enable mimalloc allocator" ON)
option(ENABLE_REFCOUNT "enable reference counting for managed runtime values" ON)
if (ENABLE_REFCOUNT)
    add_compile_definitions(ENABLE_REFCOUNT=1)
    message(STATUS "REFERENCE COUNTING ENABLED")
else ()
    add_compile_definitions(ENABLE_REFCOUNT=0)
    message(STATUS "REFERENCE COUNTING DISABLED")
endif ()

# Python UDF support: OFF (default), CPYTHON (embed system CPython), or WASM
# (run a sandboxed CPython compiled to WebAssembly via the bundled cpython-wasm
# submodule + WAMR runtime).
if(NOT DEFINED ENABLE_PYTHON)
    set(ENABLE_PYTHON "OFF" CACHE STRING "Enable Python support: OFF, CPYTHON, WASM")
else()
    set(ENABLE_PYTHON "${ENABLE_PYTHON}" CACHE STRING "Enable Python support: OFF, CPYTHON, WASM" FORCE)
endif()
set_property(CACHE ENABLE_PYTHON PROPERTY STRINGS "OFF;CPYTHON;WASM")
message(STATUS "ENABLE_PYTHON=${ENABLE_PYTHON}")
if(ENABLE_PYTHON STREQUAL "CPYTHON")
    # Headers are always required. Embed (libpython) is only needed by the
    # standalone binaries that start their own interpreter (sql, run-sql,
    # sqlite-tester, ...). The pybridge .so is loaded INTO a running Python
    # process — symbols resolve at load time, so headers alone suffice. This
    # matters for manylinux build images (cp312-cp312) which ship a statically
    # linked python3 with no libpython.so.
    find_package(Python3 3.12 REQUIRED COMPONENTS Development.Module)
    find_package(Python3 3.12 OPTIONAL_COMPONENTS Development.Embed)
    message(STATUS "Using Python from ${Python3_INCLUDE_DIRS} (libs: ${Python3_LIBRARIES})")
    include_directories(${Python3_INCLUDE_DIRS})
    add_compile_definitions(USE_CPYTHON_RUNTIME=1)
elseif(ENABLE_PYTHON STREQUAL "WASM")
    message(STATUS "Configuring CPython WASM support")
    add_compile_definitions(USE_CPYTHON_WASM_RUNTIME=1)
    # WAMR's os_thread_get_stack_boundary() caches a per-thread native-stack
    # boundary computed from pthread_attr_getstack and clamped to the top
    # APP_THREAD_STACK_SIZE_MAX bytes (default 8 MB). Our worker pthread stack
    # holds 64 fiber stacks + a worker main stack (~66 MB total), and the cache
    # is hit once per worker thread regardless of which fiber is active. Bump
    # the max so the boundary lands at the bottom of the whole region — every
    # fiber's SP is then in-range.
    add_compile_definitions(APP_THREAD_STACK_SIZE_MAX=134217728)
    # WAMR's stack HW bound check would mprotect a guard page at the bottom of
    # what it sees as the pthread stack — i.e. below fiber 0's slot. Our
    # scheduler already places PROT_NONE guard pages there, so WAMR's
    # touch_pages probe hits one and segfaults. Disable WAMR's guard install;
    # we already get stack-overflow protection from the scheduler's guards.
    add_compile_definitions(WASM_DISABLE_STACK_HW_BOUND_CHECK=1)
    include_directories(${PROJECT_SOURCE_DIR}/vendored/cpython-wasm/wasm-micro-runtime/core/iwasm/include)
    add_subdirectory(${PROJECT_SOURCE_DIR}/vendored/cpython-wasm ${CMAKE_CURRENT_BINARY_DIR}/cpython-wasm)
endif()
if (ENABLE_MIMALLOC)
    add_subdirectory(vendored/mimalloc EXCLUDE_FROM_ALL)
    message(STATUS "MIMALLOC ENABLED")
else ()
    message(STATUS "MIMALLOC DISABLED")
endif ()

find_package(Clang 20.1 REQUIRED)
find_package(LLVM 20.1 REQUIRED)
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")
set(MLIR_DIR "${LLVM_DIR}/../mlir")
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
find_package(MLIR 20.1 REQUIRED)

set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${CLANG_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(AddClang)
include(HandleLLVMOptions)
set("CLANG_VERSION" ${LLVM_VERSION_MAJOR}.${LLVM_VERSION_MINOR}.${LLVM_VERSION_PATCH})
include_directories(${ARROW_INCLUDE_DIR})

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${CLANG_INCLUDE_DIRS})

include_directories(${PROJECT_SOURCE_DIR}/include)
include_directories(${PROJECT_SOURCE_DIR}/vendored)

add_subdirectory(${PROJECT_SOURCE_DIR}/vendored/linenoise-ng/ EXCLUDE_FROM_ALL)


include_directories(${PROJECT_BINARY_DIR}/include)
link_directories(${LLVM_BUILD_LIBRARY_DIR})
# Note: `add_definitions(${LLVM_DEFINITIONS})` would be the conventional next
# line here, but it is both redundant and broken. HandleLLVMOptions (included
# above) already calls `add_compile_definitions(__STDC_{CONSTANT,FORMAT,LIMIT}_MACROS)`
# into the directory; and its `get_compile_definitions()` helper overwrites
# `LLVM_DEFINITIONS` with the current directory's COMPILE_DEFINITIONS folded
# into a single space-joined string. Re-adding that string would (a) drop the
# original `-D_GNU_SOURCE`, (b) glue subsequent flags onto the first user
# definition's value (e.g. `-DENABLE_REFCOUNT="1 -D__STDC_..."`), tripping
# `-Wmacro-redefined`.
set(LLVM_LINK_COMPONENTS
        Support
        Core
        nativecodegen
        OrcJIT
)
if (CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64" OR CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
    set(LLVM_LINK_COMPONENTS ${LLVM_LINK_COMPONENTS} AArch64)
elseif (CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
    set(LLVM_LINK_COMPONENTS ${LLVM_LINK_COMPONENTS} X86)
else ()
    message(FATAL_ERROR "Unsupported architecture: ${CMAKE_SYSTEM_PROCESSOR}")
endif ()

add_custom_target(build_includes)
add_custom_target(build_dialect_includes)
add_dependencies(build_includes build_dialect_includes)
set(runtime_funcs_ptr_libs "")
add_subdirectory(include)
add_subdirectory(tools/build-tools)
gen_rt_def(dump-rt-defs "DumpRuntime.h")
gen_rt_def(string-rt-defs "StringRuntime.h")
gen_rt_def(list-rt-defs "ListRuntime.h")
gen_rt_def(date-rt-defs "DateRuntime.h")
gen_rt_def(decimal-rt-defs "DecimalRuntime.h")
gen_rt_def(integer-rt-defs "IntegerRuntime.h")
gen_rt_def(float-rt-defs "FloatRuntime.h")
gen_rt_def(timing-rt-defs "Timing.h")
gen_rt_def(tb-arrow-column-defs "ArrowColumn.h")
gen_rt_def(tb-arrow-table-defs "ArrowTable.h")
gen_rt_def(ds-it-rt-defs "DataSourceIteration.h")
gen_rt_def(join-ht-rt-defs "LazyJoinHashtable.h")
gen_rt_def(oa-join-ht-rt-defs "OpenAddressingMultiMap.h")
gen_rt_def(ht-rt-defs "Hashtable.h")
gen_rt_def(ec-rt-defs "ExecutionContext.h")
gen_rt_def(db-rt-defs "RelationHelper.h")
gen_rt_def(grow-buf-rt-defs "GrowingBuffer.h")
gen_rt_def(buf-rt-defs "Buffer.h")
gen_rt_def(stv-rt-defs "SegmentTreeView.h")
gen_rt_def(heap-rt-defs "Heap.h")
gen_rt_def(idx-rt-defs "LingoDBHashIndex.h")
gen_rt_def(hmm-rt-defs "HashMultiMap.h")
gen_rt_def(tls-rt-defs "ThreadLocal.h")
gen_rt_def(st-rt-defs "SimpleState.h")
gen_rt_def(paht-rt-defs "PreAggregationHashtable.h")
gen_rt_def(lock-rt-defs "EntryLock.h")
gen_rt_def(tracing-rt-defs "Tracing.h")
gen_rt_def(py-rt-defs "PythonRuntime.h")
gen_rt_def(gpu-rt-defs "GPU/DeviceRTWrapper.h")
# A plugged-in GPU backend's own host runtime functions for generated code (headers relative to
# include/lingodb/runtime, see cmake/GpuBackend<TARGET>.cmake).
foreach (backend_rt_header ${LINGODB_GPU_BACKEND_RT_HEADERS})
    string(MAKE_C_IDENTIFIER "${backend_rt_header}" backend_rt_id)
    gen_rt_def(gpu-backend-${backend_rt_id}-rt-defs "${backend_rt_header}")
endforeach ()
message("cpp files ${runtime_funcs_ptr_libs}")
string(REPLACE " " ";" runtime_funcs_ptr_libs "${runtime_funcs_ptr_libs}")

add_library(runtime_funcs_ptr ${runtime_funcs_ptr_libs})
add_dependencies(runtime_funcs_ptr build_includes)
add_subdirectory(src/runtime)
target_link_libraries(runtime_funcs_ptr PUBLIC GPU-rt)
add_subdirectory(src/utility)
add_subdirectory(src/scheduler)
add_subdirectory(src/compiler)
add_subdirectory(src/compiler/mlir-support)

add_subdirectory(src/compiler/Dialect/RelAlg)
add_subdirectory(src/compiler/Dialect/TupleStream)
add_subdirectory(src/compiler/Dialect/SubOperator)

add_subdirectory(src/compiler/Dialect/DB)
add_subdirectory(src/compiler/Dialect/Arrow)
add_subdirectory(src/compiler/Dialect/util)
add_subdirectory(src/compiler/Dialect/PyInterp)

add_subdirectory(src/compiler/Conversion/DBToStd)
add_subdirectory(src/compiler/Conversion/ArrowToStd)
add_subdirectory(src/compiler/Conversion/RelAlgToSubOp)
add_subdirectory(src/compiler/Conversion/SubOpToControlFlow)
add_subdirectory(src/compiler/Conversion/PyInterpLowering)

add_subdirectory(src/compiler/Conversion/UtilToLLVM)

get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
get_property(translation_libs GLOBAL PROPERTY MLIR_TRANSLATION_LIBS)
get_property(extension_libs GLOBAL PROPERTY MLIR_EXTENSION_LIBS)
set(LIBS
        ${dialect_libs}
        ${extension_libs}
        ${conversion_libs}
        ${translation_libs}
        MLIRCompilerHelper
        MLIROptLib
        MLIRRelAlg
        MLIRTupleStream
        MLIRSubOperator
        MLIRUtil
        MLIRDB
        MLIRArrow
        MLIRPyInterp
        MLIRPyInterpToStd
        MLIRIR
        MLIRParser
        MLIRPass
        MLIRSupport
        MLIRLLVMToLLVMIRTranslation
        MLIRTargetLLVMIRExport
        MLIRSupport
        MLIRAnalysis
        MLIRCallInterfaces
        MLIRSideEffectInterfaces
        MLIRTransforms
        MLIRMathTransforms
)

if (ENABLE_GPU_BACKEND)
    # Device lowering + serialization (gpu-module-to-binary -> hsaco / fatbin) and
    # the host gpu-to-llvm runtime glue. Listed explicitly because the vendor
    # *target* libs are not part of the auto-collected dialect/conversion lists.
    list(APPEND LIBS
            MLIRGPUDialect
            MLIRGPUTransforms
            MLIRGPUToLLVMIRTranslation
    )
    list(APPEND LIBS ${LINGODB_GPU_BACKEND_MLIR_LIBS})
    if (LINGODB_GPU_TARGET STREQUAL "CUDA")
        list(APPEND LIBS
                MLIRGPUToNVVMTransforms
                MLIRNVVMDialect
                MLIRNVVMTarget
                MLIRNVVMToLLVMIRTranslation
        )
    elseif (LINGODB_GPU_TARGET STREQUAL "HIP")
        list(APPEND LIBS
                MLIRGPUToROCDLTransforms
                MLIRROCDLDialect
                MLIRROCDLTarget
                MLIRROCDLToLLVMIRTranslation
                MLIRAMDGPUDialect
                MLIRAMDGPUToROCDL
                MLIRMathToROCDL
        )
    endif ()
endif (ENABLE_GPU_BACKEND)

find_package(BISON REQUIRED)
find_package(FLEX REQUIRED)
set(PRECOMPILED_CC_PATH "${CMAKE_CURRENT_BINARY_DIR}/precompiled_bitcode.cc")
add_subdirectory(src/catalog)
add_subdirectory(src/execution)
add_subdirectory(src/compiler/frontend)
add_subdirectory(src/tools)
add_subdirectory(tools)
if (COMMAND lingodb_gpu_backend_targets)
    lingodb_gpu_backend_targets()
endif ()
if (ENABLE_TESTS)
    add_subdirectory(test)
endif ()
