// The cooperative row sort (cudaRT's sortGrowingBufferCoop and sortFlatRowsCoop) on a GPU target
// without kGpuGridSync: its phases run as one dispatch each over the whole grid, the dispatch
// boundary standing in for grid.sync(), and the host, which knows n, drives the merge levels.
#pragma once
#include "DeviceFunctions.h"

namespace lingodb::compiler::subop_to_cf {

// Marks a comparator for rows in block-shared memory, and the runtime parameters taking one. The
// Metal emitter prints them with threadgroup pointers (MetalCEmitter.cpp uses the same name).
inline constexpr llvm::StringLiteral kThreadgroupPointersAttr = "metal.threadgroup_pointers";

class GpuRowSort {
   public:
   GpuRowSort(SubOpRewriter& rewriter, mlir::Location loc, mlir::func::FuncOp cmpFn, mlir::Value typeSize, mlir::Value stream)
      : rewriter(rewriter), loc(loc), cmpFn(cmpFn), typeSize(typeSize), stream(stream) {}

   // `rows` (n rows, after the step kernel flattened the GrowingBuffer into them with
   // sortFlattenSegments) sorted, in `rows` or `spare`; returns which.
   mlir::Value sortRows(mlir::Value rows, mlir::Value spare, mlir::Value n);
   // The TopK gather's rows sorted, in a new buffer it returns.
   mlir::Value sortGather(mlir::Value gather);
   // The merge levels sortRows runs on n rows (i32); with an even count the rows end up in `rows`.
   mlir::Value numMergeLevels(mlir::Value n);

   private:
   SubOpRewriter& rewriter;
   mlir::Location loc;
   mlir::func::FuncOp cmpFn;
   mlir::Value typeSize; // i32
   mlir::Value stream;

   // The phases: tile sort (in place, or from the gather) and the merge levels after it.
   void sortTiles(mlir::Value rows, mlir::Value n);
   void sortGatherTiles(mlir::Value gather, mlir::Value rows);
   mlir::Value mergeLevels(mlir::Value rows, mlir::Value spare, mlir::Value n);
   // The run width after the tile phase (metalRT::sortTileRows), i32.
   mlir::Value tileRows();
   mlir::func::FuncOp threadgroupComparator();
   // A kernel that calls `callee` with its arguments, and the comparator at `cmpPos`.
   mlir::gpu::GPUFuncOp kernel(mlir::func::FuncOp callee, std::optional<unsigned> cmpPos = {}, mlir::func::FuncOp cmp = {});
   void launch(mlir::gpu::GPUFuncOp kernel, mlir::ValueRange args);
};

} // namespace lingodb::compiler::subop_to_cf
