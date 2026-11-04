#ifndef LINGODB_RUNTIME_GPU_CUDA_QUERYALLOC_H
#define LINGODB_RUNTIME_GPU_CUDA_QUERYALLOC_H

#include <cstddef>

// Query-scoped device allocation registry. Several runtime helpers (join hash tables,
// hash-indexed views, TopK heaps, the pre-aggregation directory) cudaMalloc device buffers that
// live for the duration of ONE query and were never freed -> device memory grew across queries
// until OOM (notably at SF10, where the per-query join tables are hundreds of MiB). Mirroring the
// CPU, these are freed at the end of each query: a site registers its pointer with
// mgpu_track_query_alloc, and mgpu_free_query_allocs releases all of them (called from the
// between-query sync hook, after the device has been synchronized).
extern "C" void mgpu_track_query_alloc(void* ptr);
extern "C" void mgpu_free_query_allocs();

// Allocate a query-scoped device buffer from the persistent on-device BumpAllocator arena instead of
// cudaMallocAsync (pure pointer-bump; no driver call / page materialization). Reclaimed by the arena
// reset between queries, so the result must NOT be passed to mgpu_track_query_alloc / cudaFree.
extern "C" void* mgpu_bump_alloc(unsigned long long size);

// Query-scoped allocation routed by size: large -> bump arena (not tracked), small -> async pool
// (tracked, freed at the boundary). Use for query-scoped buffers whose size varies widely; it avoids
// paying the bump kernel+D2H overhead on small/frequent allocations. See mgpu_query_alloc in
// BumpAllocator.cu for the threshold.
extern "C" void* mgpu_query_alloc(unsigned long long size);

#endif // LINGODB_RUNTIME_GPU_CUDA_QUERYALLOC_H
