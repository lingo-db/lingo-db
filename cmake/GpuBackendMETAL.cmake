# The Metal GPU backend (-DENABLE_GPU_BACKEND=ON -DLINGODB_GPU_TARGET=METAL), see the top-level
# CMakeLists for the variables a GPU backend sets.
#
# Metal Shading Language is not source-compatible with CUDA/HIP, so Metal has its own device
# runtime under runtime/GPU/METAL implementing the same contract. Its .metal sources are compiled to
# .air by the Apple toolchain at build time; a query's MSL is compiled and linked with them into a
# .metallib at query time (MetalCBackend). The host side is plain C++ against the vendored metal-cpp
# headers.
if (NOT APPLE)
    message(FATAL_ERROR "LINGODB_GPU_TARGET=METAL requires macOS (Apple Metal framework).")
endif ()
find_library(METAL_FRAMEWORK Metal REQUIRED)
find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
find_library(QUARTZCORE_FRAMEWORK QuartzCore REQUIRED)
find_library(IOKIT_FRAMEWORK IOKit REQUIRED)
find_library(COREFOUNDATION_FRAMEWORK CoreFoundation REQUIRED)
include_directories(${PROJECT_SOURCE_DIR}/metal-cpp)
set(METAL_RUNTIME_AIR_DIR "${CMAKE_BINARY_DIR}/metal-rt-air"
    CACHE PATH "Directory holding pre-compiled .air files for the Metal runtime")

set(LINGODB_GPU_DEFS GPU_ENABLED=1 CUDA_GPU_ENABLED=0 METAL_GPU_ENABLED=1
    LINGODB_GPU_TARGET_HEADER="lingodb/runtime/GPU/METAL/GpuTarget.h"
    METAL_RUNTIME_AIR_DIR="${METAL_RUNTIME_AIR_DIR}")
set(LINGODB_GPU_BACKEND_RUNTIME_SOURCES
    ${PROJECT_SOURCE_DIR}/src/runtime/GPU/METAL/DeviceRTWrapperMetal.cpp
    ${PROJECT_SOURCE_DIR}/src/runtime/GPU/METAL/MetalCommandBatch.cpp
    ${PROJECT_SOURCE_DIR}/src/runtime/GPU/METAL/MetalDevice.cpp
    ${PROJECT_SOURCE_DIR}/src/runtime/GPU/METAL/MetalDiagnostics.cpp
    ${PROJECT_SOURCE_DIR}/src/runtime/GPU/METAL/MetalKernelLaunch.cpp
    ${PROJECT_SOURCE_DIR}/src/runtime/GPU/METAL/MetalLaunchGeometry.cpp
    ${PROJECT_SOURCE_DIR}/src/runtime/GPU/METAL/MetalMemoryManager.cpp
    ${PROJECT_SOURCE_DIR}/src/runtime/GPU/METAL/MetalUnifiedHeap.cpp
    ${PROJECT_SOURCE_DIR}/src/runtime/GPU/METAL/MetalCppImpl.cpp)
set(LINGODB_GPU_BACKEND_RUNTIME_LIBS ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK} ${QUARTZCORE_FRAMEWORK} ${IOKIT_FRAMEWORK} ${COREFOUNDATION_FRAMEWORK})
# The kernel launches of the host code MetalCEmitter generates.
set(LINGODB_GPU_BACKEND_RT_HEADERS GPU/METAL/MetalKernelLaunch.h)
set(LINGODB_GPU_BACKEND_EXECUTION_SOURCES
    ${PROJECT_SOURCE_DIR}/src/execution/MetalCBackend.cpp
    ${PROJECT_SOURCE_DIR}/src/execution/MetalCEmitter.cpp)
set(LINGODB_GPU_BACKEND_LOWERING_SOURCES
    ${PROJECT_SOURCE_DIR}/src/compiler/Conversion/SubOpToControlFlow/Patterns/MetalPatterns.cpp)
# MetalCBackend links the per-query MSL with the runtime's .air files; MetalCEmitter uses the
# generated definitions of MetalKernelLaunch.h.
set(LINGODB_GPU_BACKEND_DEPENDENCIES metal-rt-air gpu-backend-GPU_METAL_MetalKernelLaunch_h-rt-defs)

function(lingodb_gpu_backend_targets)
    file(MAKE_DIRECTORY ${METAL_RUNTIME_AIR_DIR})
    set(METAL_RT_DIR "${PROJECT_SOURCE_DIR}/src/runtime/GPU/METAL")
    set(METAL_RT_SOURCES
            DeviceHeap.metal
            FlexibleBuffer.metal
            LazyJoinHashtable.metal
            OpenAddressingMultiMap.metal
            PreAggregationHashTable.metal
            RTDeviceFuncsIface.metal
            Vector.metal
            ArrowFuncs.metal
            StringFuncs.metal
            DateFuncs.metal
            GpuHeap.metal
            Sort.metal
            WindowFuncs.metal
    )
    set(METAL_RT_AIR_FILES "")
    foreach (METAL_SRC ${METAL_RT_SOURCES})
        get_filename_component(METAL_NAME ${METAL_SRC} NAME_WE)
        set(AIR_OUT "${METAL_RUNTIME_AIR_DIR}/${METAL_NAME}.air")
        set(DEP_OUT "${METAL_RUNTIME_AIR_DIR}/${METAL_NAME}.d")
        add_custom_command(
                OUTPUT ${AIR_OUT}
                COMMAND xcrun -sdk macosx metal -c "${METAL_RT_DIR}/${METAL_SRC}"
                        -I "${PROJECT_SOURCE_DIR}/include"
                        -MMD -MF ${DEP_OUT}
                        -o ${AIR_OUT}
                DEPENDS "${METAL_RT_DIR}/${METAL_SRC}"
                DEPFILE ${DEP_OUT}
                COMMENT "Compiling Metal runtime ${METAL_NAME}.metal"
        )
        list(APPEND METAL_RT_AIR_FILES ${AIR_OUT})
    endforeach ()
    add_custom_target(metal-rt-air ALL DEPENDS ${METAL_RT_AIR_FILES})
endfunction()
