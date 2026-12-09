

add_mlir_conversion_library(MLIRSubOpToControlFlow
        SubOpToControlFlow.cpp
        SubOpRewriter.cpp
        GpuRowSort.cpp
        Patterns/ResultTable.cpp
        Patterns/SimpleState.cpp
        Patterns/StateContextSwitch.cpp
        Patterns/KernelLocal.cpp
        Patterns/Table.cpp
        Patterns/Buffer.cpp
        Patterns/OAMultiMap.cpp
        Patterns/HashMap.cpp
        Patterns/HashMultiMap.cpp
        Patterns/ExternalHashIndex.cpp
        Patterns/SortedView.cpp
        Patterns/Views.cpp
        Patterns/ContinuousView.cpp
        Patterns/Heap.cpp
        Patterns/PreAggregation.cpp
        Patterns/PreAggregationLookup.cpp
        Patterns/Reduce.cpp
        Patterns/ReduceLock.cpp
        Patterns/Buffering.cpp
        Patterns/TupleStream.cpp
        # A plugged-in GPU backend's lowering (its populateBackendPatternsGPU), see cmake/GpuBackend<TARGET>.cmake.
        ${LINGODB_GPU_BACKEND_LOWERING_SOURCES}

        ADDITIONAL_HEADER_DIRS
        ../../../lingodb/compiler/Conversion/SubOpToControlFlow

        DEPENDS
        join-ht-rt-defs
        oa-join-ht-rt-defs
        ht-rt-defs
        hmm-rt-defs
        ds-it-rt-defs
        grow-buf-rt-defs
        buf-rt-defs
        stv-rt-defs
        heap-rt-defs
        idx-rt-defs
        tls-rt-defs
        st-rt-defs
        paht-rt-defs
        db-rt-defs
        tracing-rt-defs
        lock-rt-defs
        LINK_COMPONENTS
        Core

        LINK_LIBS PUBLIC
        MLIRIR
        MLIRDB
        MLIRArrow
        MLIRSubOperator
        runtime_funcs_ptr
)

lingodb_apply_gpu_defs(MLIRSubOpToControlFlow PRIVATE)
