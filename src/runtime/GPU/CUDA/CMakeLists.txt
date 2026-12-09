# GPU runtime build. Targets NVIDIA (CUDA) or AMD (HIP) depending on
# LINGODB_GPU_TARGET; the *.cu sources are shared and written in CUDA spelling,
# with include/lingodb/runtime/GPU/gpu_rt_compat.h aliasing the cuda* symbols to
# hip* on the AMD side.
#
# Two products are built from the same *.cu sources on both targets:
#   1. CUDA-lingodb-rt          -- a host library (StaticKernels.cu) holding the
#                                  statically-compiled build kernels + their host
#                                  launchers (mgpu_* etc.).
#   2. RTDeviceFuncs.bc         -- LLVM bitcode (NVPTX or AMDGPU) of the device
#                                  runtime functions (_mlir_ciface_*) that MLIR's
#                                  attach-target links into the JIT'd query kernels
#                                  (consumed via GPU_BC_DIR).

# Force-include the compatibility shim into every GPU translation unit so the
# runtime header and the cuda*->hip* aliases (plus LINGODB_WAVE_LANES /
# LINGODB_FULL_LANE_MASK) are present before anything else, regardless of include
# order in the original sources.
set(GPU_COMPAT_INCLUDE "${CMAKE_SOURCE_DIR}/include/lingodb/runtime/GPU/gpu_rt_compat.h")

# Exposed to MLIR: device runtime functions compiled to LLVM bitcode.
set(CUDA_DEVICE_RT
        Vector.cu
        FlexibleBuffer.cu
        LazyJoinHashtable.cu
        PreAggregationHashTable.cu
        GpuHeap.cu
        RTDeviceFuncsIface.cu
        Sort.cu
        WindowFuncs.cu
        StringFuncs.cu
        DateFuncs.cu
        MathFuncs.cu
        ArrowFuncs.cu
        ResultTable.cu
        BumpAllocator.cu
)

# Track plain .h as well as .cuh: BumpAllocator.h / QueryAlloc.h / gpu_rt_compat.h are pulled in
# by these .cu files, and globbing only *.cuh meant editing them left RTDeviceFuncs.bc stale
# (the JIT then linked device code built from the OLD header while the statically compiled lib
# had the new one -- silently divergent device behaviour).
file(GLOB_RECURSE CUDA_HEADERS
        ${CMAKE_SOURCE_DIR}/include/lingodb/runtime/GPU/CUDA/*.cuh
        ${CMAKE_SOURCE_DIR}/include/lingodb/runtime/GPU/CUDA/*.h
        ${CMAKE_SOURCE_DIR}/include/lingodb/runtime/GPU/gpu_rt_compat.h
)

if (LINGODB_GPU_TARGET STREQUAL "CUDA")
    # ========================= NVIDIA / CUDA =========================
    find_package(CUDAToolkit REQUIRED)

    if (ENABLE_GPU_BACKEND)
        find_library(CUDA_DRIVER_LIBRARY cuda HINTS ${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES} REQUIRED)
        add_library(lingodb-mlir_cuda_runtime
                SHARED
                ${CMAKE_SOURCE_DIR}/vendored/CudaRuntimeWrappers.cpp
        )
        target_include_directories(lingodb-mlir_cuda_runtime
                PRIVATE
                ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
        )
        # ptxas-as-a-library: lets us compile PTX->cubin off-context and in parallel
        # (the driver's cuModuleLoadDataEx serializes PTX JIT on a per-context lock).
        target_link_libraries(lingodb-mlir_cuda_runtime
                PRIVATE
                ${CUDA_DRIVER_LIBRARY}
                CUDA::nvptxcompiler_static
        )
        get_target_property(CUDA_RT_OUTPUT_DIR lingodb-mlir_cuda_runtime LIBRARY_OUTPUT_DIRECTORY)
    endif (ENABLE_GPU_BACKEND)

    # CUDA 13 relocated the CCCL / libcu++ headers (the <cuda/std/*> tree) out of
    # <toolkit>/include into <toolkit>/include/cccl, which is NOT on clang's or nvcc's
    # default CUDA include path. Headers like <cooperative_groups.h> still do
    # `#include <cuda/std/type_traits>`, so the build fails with "file not found".
    # Detect the relocated dir (if present) and add it explicitly below. No-op on
    # CUDA <= 12, where <cuda/std> still lives in the base include dir.
    set(CCCL_INCLUDE_DIR "")
    foreach (_inc IN LISTS CUDAToolkit_INCLUDE_DIRS)
        if (IS_DIRECTORY "${_inc}/cccl/cuda/std")
            set(CCCL_INCLUDE_DIR "${_inc}/cccl")
            break()
        endif ()
    endforeach ()
    if (CCCL_INCLUDE_DIR)
        message(STATUS "Using relocated CCCL headers (CUDA 13+): ${CCCL_INCLUDE_DIR}")
        set(CCCL_CLANG_FLAG "-I${CCCL_INCLUDE_DIR}")
    else ()
        set(CCCL_CLANG_FLAG)
    endif ()

    # CUDA 13 removed <texture_fetch_functions.h>, but clang's
    # __clang_cuda_runtime_wrapper.h (used for the --cuda-device-only bitcode compile
    # below) still includes it unconditionally -> "file not found" on every *.bc
    # target. Generate an empty stub and put it on the include path when the real
    # header is genuinely gone, so the build needs no out-of-tree CPATH hack.
    set(CUDA_SHIM_FLAG)
    set(_tex_hdr_found FALSE)
    foreach (_inc IN LISTS CUDAToolkit_INCLUDE_DIRS)
        if (EXISTS "${_inc}/texture_fetch_functions.h")
            set(_tex_hdr_found TRUE)
            break()
        endif ()
    endforeach ()
    if (NOT _tex_hdr_found)
        set(CUDA_SHIM_DIR "${CMAKE_CURRENT_BINARY_DIR}/cuda-compat-shim")
        file(MAKE_DIRECTORY "${CUDA_SHIM_DIR}")
        file(WRITE "${CUDA_SHIM_DIR}/texture_fetch_functions.h"
                "#pragma once\n// Empty stub: CUDA 13 removed this header, clang's CUDA wrapper still includes it.\n")
        message(STATUS "CUDA 13+ detected: using texture_fetch_functions.h stub in ${CUDA_SHIM_DIR}")
        set(CUDA_SHIM_FLAG "-I${CUDA_SHIM_DIR}")
    endif ()

    # Target SM. Autodetect from the installed GPU, override with -DLINGODB_GPU_ARCH.
    # The bitcode bakes this in; the JIT (getChipStr()) autodetects at runtime, so a
    # mismatch means the NVVM serializer emits PTX for the wrong subtarget.
    if (NOT DEFINED LINGODB_GPU_ARCH)
        execute_process(
                COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
                OUTPUT_VARIABLE _cc_raw
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
        )
        string(REPLACE "\n" ";" _cc_list "${_cc_raw}")
        set(_arch_nums "")
        foreach (cc IN LISTS _cc_list)
            string(REPLACE "." "" cc_num "${cc}")
            list(APPEND _arch_nums "${cc_num}")
        endforeach ()
        list(REMOVE_DUPLICATES _arch_nums)
        if (_arch_nums)
            list(GET _arch_nums 0 CUDA_ARCH)
        else ()
            set(CUDA_ARCH "80")
        endif ()
    else ()
        string(REGEX REPLACE "^sm_" "" CUDA_ARCH "${LINGODB_GPU_ARCH}")
    endif ()
    message(STATUS "LingoDB GPU (CUDA) target arch: sm_${CUDA_ARCH}")

    # Exposed to C++: host library with statically-compiled build kernels.
    add_library(CUDA-lingodb-rt
            StaticKernels.cu
    )
    set_target_properties(CUDA-lingodb-rt PROPERTIES
            CUDA_ARCHITECTURES "${CUDA_ARCH}"
            POSITION_INDEPENDENT_CODE ON
    )
    target_include_directories(CUDA-lingodb-rt PUBLIC ${CMAKE_SOURCE_DIR}/include ${CUDAToolkit_INCLUDE_DIRS})
    if (CCCL_INCLUDE_DIR)
        target_include_directories(CUDA-lingodb-rt PUBLIC ${CCCL_INCLUDE_DIR})
    endif ()
    target_compile_features(CUDA-lingodb-rt PUBLIC cuda_std_20)
    target_compile_options(CUDA-lingodb-rt PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-O3>
            $<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=-v>
            # SHELL: keeps "-include <path>" as two arguments. nvcc mis-handles the
            # joined -include<path> form: it forwards it verbatim to the host compiler
            # in a phase where the -D flags are not in effect, so gpu_rt_compat.h is
            # preprocessed WITHOUT LINGODB_GPU_CUDA and takes the HIP branch (device
            # pass is fine, host pass then fails on <hip/hip_runtime.h>).
            "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-include ${GPU_COMPAT_INCLUDE}>"
    )
    # `utility` is needed because StaticKernels.cu (via Properties.cu) instantiates
    # GlobalSetting<...>, whose ctor/dtor reference out-of-line Setting symbols.
    # Declaring the dependency explicitly makes CMake order `utility` after this
    # archive in every consumer's link line (otherwise consumers that list utility
    # before runtime, e.g. via COMMON_LIBS, get undefined references).
    target_link_libraries(CUDA-lingodb-rt PRIVATE CUDA::cudart CUDA::cuda_driver lingodb-mlir_cuda_runtime utility)

    if (NOT DEFINED GPU_STANDALONE)
        # NOTE: the *.bc device compile uses clang, not nvcc -- MLIR's NVVM
        # attach-target consumes LLVM bitcode. Needs a clang new enough for the
        # installed CUDA (clang-20 handles CUDA 12/13 with -Wunknown-cuda-version).
        foreach (CUDA_FILE ${CUDA_DEVICE_RT})
            string(REPLACE ".cu" ".bc" BITCODE_FILE "${CUDA_FILE}")
            add_custom_command(
                    OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${BITCODE_FILE}
                    COMMAND clang++-20
                    ARGS
                    -I ${CMAKE_SOURCE_DIR}/include
                    ${CCCL_CLANG_FLAG}
                    ${CUDA_SHIM_FLAG}
                    --cuda-device-only
                    --cuda-gpu-arch=sm_${CUDA_ARCH}
                    -emit-llvm
                    -std=c++20
                    # crt/math_functions.hpp declares __rsqrt with this specifier macro,
                    # which only nvcc predefines; without it clang fails to parse it.
                    -D _NV_RSQRT_SPECIFIER=
                    -DLINGODB_GPU_CUDA=1
                    -O3
                    -include ${GPU_COMPAT_INCLUDE}
                    -c ${CMAKE_CURRENT_SOURCE_DIR}/${CUDA_FILE}
                    -o ${CMAKE_CURRENT_BINARY_DIR}/${BITCODE_FILE}
                    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${CUDA_FILE} ${CUDA_HEADERS}
                    VERBATIM
            )
            list(APPEND BITCODE_FILES ${CMAKE_CURRENT_BINARY_DIR}/${BITCODE_FILE})
        endforeach ()

        # NOTE: deliberately NOT running strip_llvm_used.sh here (the AMD path does).
        # On NVIDIA the `llvm.used` pin is load-bearing, not just a compile-time cost:
        # the host sets the device globals `bufferSpace` / `globalAllocator` through
        # cuModuleGetGlobal, and nothing in the JIT'd kernel references them, so once
        # the pin is gone globalDCE drops them from the module. The lookups then fail
        # with CUDA_ERROR_NOT_FOUND and the kernels fault on the unset pointers.
        add_custom_command(
                OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/RTDeviceFuncs.bc
                COMMAND llvm-link-20 ${BITCODE_FILES} -o ${CMAKE_CURRENT_BINARY_DIR}/RTDeviceFuncs.bc
                DEPENDS ${BITCODE_FILES}
                VERBATIM
        )

        add_custom_target(RTDeviceFuncsBc ALL
                DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/RTDeviceFuncs.bc
        )

        add_custom_target(rt_gpu_bc)
        add_dependencies(rt_gpu_bc RTDeviceFuncsBc)
    else ()
        set_target_properties(main PROPERTIES
                CUDA_ARCHITECTURES "${CUDA_ARCH}"
        )
    endif ()

else ()
    # ========================= AMD / ROCm (HIP) =========================
    find_package(hip REQUIRED)

    # ROCm install root + the device clang / llvm-link used to compile the *.cu
    # sources to AMDGPU bitcode.
    if (NOT DEFINED ROCM_PATH)
        if (DEFINED ENV{ROCM_PATH})
            set(ROCM_PATH "$ENV{ROCM_PATH}")
        else ()
            set(ROCM_PATH "/opt/rocm")
        endif ()
    endif ()
    set(HIP_DEVICE_CLANG "${ROCM_PATH}/llvm/bin/clang++")
    set(HIP_LLVM_LINK "${ROCM_PATH}/llvm/bin/llvm-link")
    set(HIP_OPT "${ROCM_PATH}/llvm/bin/opt")

    # AMDGPU target ISA (e.g. gfx90a for MI210). Autodetect with amdgpu-arch, allow
    # override with -DLINGODB_GPU_ARCH=...
    #
    # The device-runtime bitcode built below bakes this arch into every function's
    # "target-cpu" attribute; the JIT (getChipStr()) autodetects the *real* device
    # arch at runtime. If the two disagree the ROCDL serializer generates ISA for the
    # wrong subtarget and lld/the assembler rejects it ("instruction not supported on
    # this GPU"). So detection here must be reliable -- a silent wrong default is a
    # hard-to-diagnose runtime failure, not a warning.
    if (NOT DEFINED LINGODB_GPU_ARCH)
        # amdgpu-arch is usually NOT on PATH; it ships next to the ROCm device clang.
        find_program(AMDGPU_ARCH_EXE amdgpu-arch
                HINTS "${ROCM_PATH}/llvm/bin" "${ROCM_PATH}/bin"
        )
        if (AMDGPU_ARCH_EXE)
            execute_process(
                    COMMAND "${AMDGPU_ARCH_EXE}"
                    OUTPUT_VARIABLE _arch_raw
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET
            )
            string(REPLACE "\n" ";" _arch_list "${_arch_raw}")
        endif ()
        if (_arch_list)
            list(GET _arch_list 0 GPU_ARCH)
        elseif (CMAKE_HIP_ARCHITECTURES AND NOT CMAKE_HIP_ARCHITECTURES MATCHES "OFF")
            # Fall back to whatever the (statically-compiled) HIP build already targets
            # so the JIT bitcode and StaticKernels can never diverge.
            list(GET CMAKE_HIP_ARCHITECTURES 0 GPU_ARCH)
            string(REGEX REPLACE ":.*$" "" GPU_ARCH "${GPU_ARCH}")
        else ()
            set(GPU_ARCH "gfx90a")
        endif ()
    else ()
        set(GPU_ARCH "${LINGODB_GPU_ARCH}")
    endif ()
    message(STATUS "LingoDB GPU (HIP) target arch: ${GPU_ARCH}")

    if (ENABLE_GPU_BACKEND)
        add_library(lingodb-mlir_cuda_runtime
                SHARED
                ${CMAKE_SOURCE_DIR}/vendored/HipRuntimeWrappers.cpp
        )
        target_link_libraries(lingodb-mlir_cuda_runtime
                PRIVATE
                hip::host
        )
        get_target_property(CUDA_RT_OUTPUT_DIR lingodb-mlir_cuda_runtime LIBRARY_OUTPUT_DIRECTORY)
    endif (ENABLE_GPU_BACKEND)

    # Exposed to C++: host library with statically-compiled build kernels.
    add_library(CUDA-lingodb-rt
            StaticKernels.cu
    )
    set_source_files_properties(StaticKernels.cu PROPERTIES LANGUAGE HIP)
    set_target_properties(CUDA-lingodb-rt PROPERTIES
            HIP_ARCHITECTURES "${GPU_ARCH}"
            POSITION_INDEPENDENT_CODE ON
    )
    target_include_directories(CUDA-lingodb-rt PUBLIC ${CMAKE_SOURCE_DIR}/include)
    target_compile_options(CUDA-lingodb-rt PRIVATE
            $<$<COMPILE_LANGUAGE:HIP>:-O3>
            $<$<COMPILE_LANGUAGE:HIP>:-std=c++20>
            # See the device-bitcode note: NDEBUG disables HIP's warp-sync mask-check
            # __hip_assert trap (statically-compiled kernels use the same warp helpers).
            $<$<COMPILE_LANGUAGE:HIP>:-DNDEBUG>
            $<$<COMPILE_LANGUAGE:HIP>:-include${GPU_COMPAT_INCLUDE}>
    )
    # `utility` is needed because StaticKernels.cu (via Properties.cu) instantiates
    # GlobalSetting<...>, whose ctor/dtor reference out-of-line Setting symbols.
    target_link_libraries(CUDA-lingodb-rt PRIVATE hip::host lingodb-mlir_cuda_runtime utility)

    if (NOT DEFINED GPU_STANDALONE)
        foreach (CUDA_FILE ${CUDA_DEVICE_RT})
            string(REPLACE ".cu" ".bc" BITCODE_FILE "${CUDA_FILE}")
            add_custom_command(
                    OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${BITCODE_FILE}
                    COMMAND ${HIP_DEVICE_CLANG}
                    ARGS
                    -x hip
                    --offload-arch=${GPU_ARCH}
                    --cuda-device-only
                    -emit-llvm
                    --no-gpu-bundle-output
                    # Relocatable device code: keep external __device__ functions that
                    # are only referenced across TUs (or from the JIT'd kernel) instead
                    # of internalizing+DCE-ing them per-TU. Without this the AMDGPU
                    # device compile strips runtime functions the kernels later call,
                    # leaving unresolved relocations the loader rejects.
                    -fgpu-rdc
                    # Match the code-object version the MLIR ROCDL attach-target emits
                    # (abiVersion 500); ROCm 7.x clang defaults to v6 and the llvm-link
                    # into the JIT'd module would otherwise conflict on the module flag.
                    -mcode-object-version=5
                    # ROCm 7.2.4's device clang is LLVM 22; the JIT/ROCDL serializer that
                    # consumes this bitcode is the system LLVM 20 lingodb links against.
                    # LLVM 21 changed llvm.lifetime.start/end to a 1-arg (ptr-only) form,
                    # which LLVM 20's verifier rejects as malformed ("immarg operand has
                    # non-immediate parameter") -- and with the in-process verifier off,
                    # SROA later segfaults on the bad intrinsic. Lifetime markers are pure
                    # optimization hints, so just don't emit them; the version-skewed
                    # intrinsic then can't poison the downstream LLVM-20 pipeline.
                    -Xclang -disable-lifetime-markers
                    # NDEBUG disables HIP's __hip_assert, which every __*_sync warp
                    # intrinsic uses (__hip_check_mask) to trap at runtime when the
                    # passed mask != the active lanes. Our warp reductions pass a full
                    # mask from divergent contexts (legal/no-op on NVIDIA), so without
                    # this the merge/aggregation kernels execute an s_trap and hang the
                    # queue. The explicit __trap() bounds checks are NOT asserts and stay.
                    -DNDEBUG
                    -std=c++20
                    -O3
                    -I ${CMAKE_SOURCE_DIR}/include
                    -include ${GPU_COMPAT_INCLUDE}
                    -c ${CMAKE_CURRENT_SOURCE_DIR}/${CUDA_FILE}
                    -o ${CMAKE_CURRENT_BINARY_DIR}/${BITCODE_FILE}
                    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${CUDA_FILE} ${CUDA_HEADERS}
                    VERBATIM
            )
            list(APPEND BITCODE_FILES ${CMAKE_CURRENT_BINARY_DIR}/${BITCODE_FILE})
        endforeach ()

        add_custom_command(
                OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/RTDeviceFuncs.bc
                # Merge every device-runtime TU into one bitcode module ...
                COMMAND ${HIP_LLVM_LINK} ${BITCODE_FILES} -o ${CMAKE_CURRENT_BINARY_DIR}/RTDeviceFuncs.linked.bc
                # ... then drop the llvm.used pin so the JIT-side link+DCE keeps only the
                # runtime functions each query actually calls (see strip_llvm_used.sh).
                # Without this the ~70 __attribute__((used)) _mlir_ciface_* functions are
                # code-generated into every kernel, costing ~5 s/query of AMDGPU codegen.
                COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/strip_llvm_used.sh ${HIP_OPT}
                ${CMAKE_CURRENT_BINARY_DIR}/RTDeviceFuncs.linked.bc
                ${CMAKE_CURRENT_BINARY_DIR}/RTDeviceFuncs.bc
                DEPENDS ${BITCODE_FILES} ${CMAKE_CURRENT_SOURCE_DIR}/strip_llvm_used.sh
                VERBATIM
        )

        add_custom_target(RTDeviceFuncsBc ALL
                DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/RTDeviceFuncs.bc
        )

        add_custom_target(rt_gpu_bc)
        add_dependencies(rt_gpu_bc RTDeviceFuncsBc)
    else ()
        set_source_files_properties(StaticKernels.cu PROPERTIES LANGUAGE HIP)
        set_target_properties(main PROPERTIES
                HIP_ARCHITECTURES "${GPU_ARCH}"
        )
    endif ()
endif ()
