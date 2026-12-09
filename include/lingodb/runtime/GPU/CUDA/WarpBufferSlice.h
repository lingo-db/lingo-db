#ifndef LINGODB_RUNTIME_GPU_CUDA_WARPBUFFERSLICE_H
#define LINGODB_RUNTIME_GPU_CUDA_WARPBUFFERSLICE_H

namespace cudaRT {
// A table-scan block keeps its warps' buffered tuples in its own slice of the device buffer space
// (getSmemPtr); the scan's block size is limited so that they fit
// (PooledDeviceMemoryManager::getScanLaunchGeometry).
constexpr unsigned kWarpBufferSliceBytes = 512000;
} // namespace cudaRT

#endif // LINGODB_RUNTIME_GPU_CUDA_WARPBUFFERSLICE_H
