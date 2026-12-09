# Do NOT use object library for CUDA
add_library(GPU STATIC
        PooledDeviceMemoryManager.cpp
        DeviceRTWrapper.cpp
        DeviceRTWrapperStubs.cpp
)
target_compile_definitions(GPU PUBLIC ${COMPILE_DEFS})
add_library(GPU-rt INTERFACE)
target_link_libraries(GPU-rt INTERFACE GPU)

if (LINGODB_GPU_CUDART)
    target_sources(GPU PRIVATE CUDA/DeviceRTWrapperCUDA.cpp)
    # CUDA/DeviceRTWrapperCUDA.cpp is host C++ but includes the
    # device struct headers (which pull in cuda_runtime.h / hip_runtime.h via the
    # compat shim) and call the vendor host APIs, so the runtime headers+libs are
    # needed at compile+link.
    if (LINGODB_GPU_TARGET STREQUAL "CUDA")
        find_package(CUDAToolkit REQUIRED)
        target_link_libraries(GPU PUBLIC CUDA::cudart)
    else ()
        find_package(hip REQUIRED)
        target_link_libraries(GPU PUBLIC hip::host)
    endif ()
    add_subdirectory(CUDA)
    if (NOT DEFINED GPU_STANDALONE)
        target_link_libraries(GPU-rt INTERFACE CUDA-lingodb-rt)
        add_dependencies(GPU-rt rt_gpu_bc)
    endif ()
endif (LINGODB_GPU_CUDART)
if (LINGODB_GPU_BACKEND_PLUGGED)
    # A GPU backend described by cmake/GpuBackend<TARGET>.cmake (see the top-level CMakeLists).
    target_sources(GPU PRIVATE ${LINGODB_GPU_BACKEND_RUNTIME_SOURCES})
    target_link_libraries(GPU PUBLIC ${LINGODB_GPU_BACKEND_RUNTIME_LIBS})
    if (LINGODB_GPU_BACKEND_DEPENDENCIES)
        add_dependencies(GPU ${LINGODB_GPU_BACKEND_DEPENDENCIES})
    endif ()
endif ()
