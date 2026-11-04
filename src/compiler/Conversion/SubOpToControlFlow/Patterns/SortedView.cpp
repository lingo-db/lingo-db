// Sorted views: sort (CPU, GPU, in-kernel per partition) and scanning the sorted result.
#include "../DeviceFunctions.h"
#include "../GpuRowSort.h"
#include "../Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

class SortLowering : public SubOpConversionPattern<subop::CreateSortedViewOp> {
   public:
   using SubOpConversionPattern<subop::CreateSortedViewOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::CreateSortedViewOp sortOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      static size_t id = 0;
      auto bufferType = mlir::cast<subop::BufferType>(sortOp.getToSort().getType());
      auto ptrType = rewriter.getPtrType();
      EntryStorageHelper storageHelper(sortOp, bufferType.getMembers(), bufferType.hasLock(), typeConverter);
      ModuleOp parentModule = sortOp->getParentOfType<ModuleOp>();
      mlir::func::FuncOp funcOp;

      rewriter.atStartOf(parentModule.getBody(), [&](SubOpRewriter& rewriter) {
         funcOp = rewriter.create<mlir::func::FuncOp>(parentModule.getLoc(), "sort_compare" + std::to_string(id++), mlir::FunctionType::get(getContext(), TypeRange({ptrType, ptrType}), TypeRange(rewriter.getI1Type())));
      });
      buildRowCompareBody(rewriter, sortOp->getLoc(), funcOp, storageHelper, sortOp.getSortBy(), &sortOp.getRegion().front());

      Value functionPointer = rewriter.create<mlir::func::ConstantOp>(sortOp->getLoc(), funcOp.getFunctionType(), SymbolRefAttr::get(rewriter.getStringAttr(funcOp.getSymName())));
      auto genericBuffer = rt::GrowingBuffer::sort(rewriter, sortOp->getLoc())({adaptor.getToSort(), functionPointer})[0];
      rewriter.replaceOpWithNewOp<util::BufferCastOp>(sortOp, typeConverter->convertType(sortOp.getType()), genericBuffer);
      return mlir::success();
   }
};

class ScanRefsSortedViewLowering : public SubOpConversionPattern<subop::ScanRefsOp> {
   public:
   using SubOpConversionPattern<subop::ScanRefsOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanRefsOp scanOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto sortedViewType = mlir::dyn_cast_or_null<subop::SortedViewType>(scanOp.getState().getType());
      if (!sortedViewType) return failure();
      ColumnMapping mapping;
      auto elementType = util::RefType::get(getContext(), EntryStorageHelper(scanOp, sortedViewType.getMembers(), sortedViewType.hasLock(), typeConverter).getStorageType());
      auto loc = scanOp->getLoc();
      auto start = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 0);
      auto end = rewriter.create<util::BufferGetLen>(loc, rewriter.getIndexType(), adaptor.getState());
      auto c1 = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 1);
      auto forOp = rewriter.create<mlir::scf::ForOp>(loc, start, end, c1, mlir::ValueRange{});
      rewriter.atStartOf(forOp.getBody(), [&](SubOpRewriter& rewriter) {
         auto currElementPtr = rewriter.create<util::BufferGetElementRef>(loc, elementType, adaptor.getState(), forOp.getInductionVar());
         mapping.define(scanOp.getRef(), currElementPtr);
         rewriter.replaceTupleStream(scanOp, mapping);
      });

      return success();
   }
};

class ScanRefsSortedViewLoweringGPU : public SubOpConversionPattern<subop::ScanRefsOp> {
   public:
   using SubOpConversionPattern<subop::ScanRefsOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanRefsOp scanOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto sortedViewType = mlir::dyn_cast_or_null<subop::SortedViewType>(scanOp.getState().getType());
      if (!sortedViewType) return failure();
      auto loc = scanOp->getLoc();
      auto* ctxt = scanOp->getContext();
      auto elementRefType = util::RefType::get(ctxt, EntryStorageHelper(scanOp, sortedViewType.getMembers(), sortedViewType.hasLock(), typeConverter).getStorageType());
      // A row-indexed result table is written at the rows' sorted positions, so any number of warps
      // keeps the order; rows that may be filtered on the way are reserved by one warp instead.
      const bool writesByIndex = kGpuRowIndexedResultTable && feedsResultTableOneToOne(scanOp.getRes());
      const bool parallelMat = !kGpuRowIndexedResultTable && parallelMaterialize();
      rewriter.sortedViewEmit.parallelMaterialize = false;
      rewriter.sortedViewEmit.rowIndex = {};

      // [Kernel zone] iterate the device-resident sorted buffer inside the kernel
      rewriter.inGPUKernelBody([&](SubOpRewriter& rewriter) {
         rewriter.loadGPUStepContext(loc, typeConverter);

         // Buffer (i128) loaded from the step context — high 64 bits is a device ptr.
         mlir::Value buffer = rewriter.getMapped(scanOp.getState());

         if (writesByIndex) {
            // Row i is written at index i, so the whole grid strides over the rows.
            auto [start, stride] = getGPUGridStride(rewriter, loc);
            mlir::Value end = rewriter.create<util::BufferGetLen>(loc, rewriter.getIndexType(), buffer);
            auto forOp = rewriter.create<mlir::scf::ForOp>(loc, start, end, stride, mlir::ValueRange{});
            rewriter.atStartOf(forOp.getBody(), [&](SubOpRewriter& rewriter) {
               auto currElementPtr = rewriter.create<util::BufferGetElementRef>(loc, elementRefType, buffer, forOp.getInductionVar());
               ColumnMapping mapping;
               mapping.define(scanOp.getRef(), currElementPtr);
               // replaceTupleStream is deferred; the materialize consumes and clears the index.
               rewriter.sortedViewEmit.rowIndex = forOp.getInductionVar();
               rewriter.replaceTupleStream(scanOp, mapping);
            });
         } else if (parallelMat) {
            // Warp-contiguous, order-preserving scan over the whole grid. Warp w of the grid owns the
            // contiguous, ascending row range [w*rowsPerWarp, min((w+1)*rowsPerWarp, N)) with rowsPerWarp = ceil(N/numWarps); its
            // lanes stride by the warp size. Each warp materializes into its own builder (the
            // materialize's builder is the grid's warp index) with the warp-cooperative appender in
            // lane order, so concatenating the builders in order reproduces the ORDER BY order. The
            // auto-sized grid holds at most one warp per builder (both are the resident warps).
            mlir::Value n = rewriter.create<util::BufferGetLen>(loc, rewriter.getIndexType(), buffer);
            mlir::Value globalId = rewriter.create<mlir::gpu::GlobalIdOp>(loc, mlir::gpu::Dimension::x);
            mlir::Value c1 = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 1);
            mlir::Value c32 = rewriter.create<mlir::arith::ConstantIndexOp>(loc, kGpuWarpSize);
            mlir::Value blockDim = rewriter.create<mlir::gpu::BlockDimOp>(loc, mlir::gpu::Dimension::x);
            mlir::Value gridDim = rewriter.create<mlir::gpu::GridDimOp>(loc, mlir::gpu::Dimension::x);
            mlir::Value numWarpsV = rewriter.create<mlir::arith::DivUIOp>(loc, rewriter.create<mlir::arith::MulIOp>(loc, gridDim, blockDim), c32);
            mlir::Value warpId = rewriter.create<mlir::arith::DivUIOp>(loc, globalId, c32);
            mlir::Value lane = rewriter.create<mlir::arith::RemUIOp>(loc, globalId, c32);
            mlir::Value nwM1 = rewriter.create<mlir::arith::SubIOp>(loc, numWarpsV, c1);
            // rowsPerWarp = max(ceil(N/numWarps), a builder's first chunk): a small result fills a few builders
            // instead of putting a row or two into every one, which the finish then gathers one by one.
            mlir::Value minRows = rewriter.create<mlir::arith::ConstantIndexOp>(loc, kGpuMinRowsPerResultBuilder);
            mlir::Value rowsPerWarp = rewriter.create<mlir::arith::MaxUIOp>(loc, rewriter.create<mlir::arith::DivUIOp>(loc, rewriter.create<mlir::arith::AddIOp>(loc, n, nwM1), numWarpsV), minRows);
            mlir::Value warpStart = rewriter.create<mlir::arith::MulIOp>(loc, warpId, rowsPerWarp);
            mlir::Value warpEnd = rewriter.create<mlir::arith::MinUIOp>(loc, rewriter.create<mlir::arith::AddIOp>(loc, warpStart, rowsPerWarp), n);
            mlir::Value startIdx = rewriter.create<mlir::arith::AddIOp>(loc, warpStart, lane);
            auto forOp = rewriter.create<mlir::scf::ForOp>(loc, startIdx, warpEnd, c32, mlir::ValueRange{});
            rewriter.atStartOf(forOp.getBody(), [&](SubOpRewriter& rewriter) {
               auto currElementPtr = rewriter.create<util::BufferGetElementRef>(loc, elementRefType, buffer, forOp.getInductionVar());
               ColumnMapping mapping;
               mapping.define(scanOp.getRef(), currElementPtr);
               // replaceTupleStream is deferred; leave enabled set, the materialize consumes+clears it.
               rewriter.sortedViewEmit.parallelMaterialize = true;
               rewriter.replaceTupleStream(scanOp, mapping);
            });
         } else {
            // Single-warp strided iteration: lane l handles elements l, l+32, …
            // The rows are placed in lane-rank order within one append (a GpuColumnBuilder append,
            // or a row reservation of a GpuResultTable), so one warp striding in lane order
            // materializes the rows in sorted order. More warps would reserve in a
            // nondeterministic order; the launch below pins blockDim.x to one warp.
            mlir::Value start = rewriter.create<mlir::gpu::ThreadIdOp>(loc, mlir::gpu::Dimension::x);
            mlir::Value stride = rewriter.create<mlir::gpu::BlockDimOp>(loc, mlir::gpu::Dimension::x);
            auto end = rewriter.create<util::BufferGetLen>(loc, rewriter.getIndexType(), buffer);
            auto forOp = rewriter.create<mlir::scf::ForOp>(loc, start, end, stride, mlir::ValueRange{});
            rewriter.atStartOf(forOp.getBody(), [&](SubOpRewriter& rewriter) {
               auto currElementPtr = rewriter.create<util::BufferGetElementRef>(loc, elementRefType, buffer, forOp.getInductionVar());
               ColumnMapping mapping;
               mapping.define(scanOp.getRef(), currElementPtr);
               rewriter.replaceTupleStream(scanOp, mapping);
            });
         }
      });

      rewriter.finalizeAndLaunchGPUKernel(loc);
      mlir::Value context = rewriter.storeGPUStepContext(loc);
      mlir::Value stream = rt::DeviceMemoryFuncs::getThreadStream(rewriter, loc)({})[0];
      // Written by index: one block per SM, each auto-sized. Per-warp builders: an auto-sized grid,
      // whose warps all have a builder. Else one warp, order preserved by the lane-ordered appender.
      mlir::Value grid = writesByIndex ? rt::DeviceMemoryFuncs::getSMCount(rewriter, loc)({})[0] : rewriter.create<arith::ConstantIntOp>(loc, parallelMat ? -1 : 1, 32).getResult();
      mlir::Value blockWarp = rewriter.create<arith::ConstantIntOp>(loc, parallelMat || writesByIndex ? -1 : kGpuWarpSize, 32);
      rewriter.callGPUStepWrapper(loc, context, grid, blockWarp, stream);
      return success();
   }
};

// In-kernel per-partition sort (window operator with ORDER BY): the group's owning thread
// flattens its GrowingBuffer and insertion-sorts the rows in place with the compiled
// comparator. Must be registered BEFORE SortLoweringGPU (which handles whole-buffer,
// kernel-launching sorts and must keep matching top-level ORDER BY).
class SortLoweringGPUInKernel : public SubOpConversionPattern<subop::CreateSortedViewOp> {
   public:
   using SubOpConversionPattern<subop::CreateSortedViewOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::CreateSortedViewOp sortOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      if (!rewriter.emitsDeviceCode()) return failure();
      static size_t id = 0;
      auto loc = sortOp.getLoc();
      auto* ctxt = sortOp.getContext();
      auto bufferType = mlir::cast<subop::BufferType>(sortOp.getToSort().getType());
      EntryStorageHelper storageHelper(sortOp, bufferType.getMembers(), bufferType.hasLock(), typeConverter);
      gpu::GPUModuleOp gpuModule = rewriter.getGPUModule();
      auto cmpFuncType = mlir::FunctionType::get(ctxt, {rewriter.getI8PtrType(), rewriter.getI8PtrType()}, {rewriter.getI1Type()});
      mlir::func::FuncOp cmpFn;
      rewriter.atStartOf(gpuModule.getBody(), [&](SubOpRewriter& rewriter) {
         cmpFn = rewriter.create<mlir::func::FuncOp>(loc, "part_sort_compare_" + std::to_string(id++), cmpFuncType);
         // Indirect-called through SortFlatSingle; keep it out of the kernel (register pressure).
         cmpFn->setAttr("passthrough", mlir::ArrayAttr::get(ctxt, {mlir::StringAttr::get(ctxt, "noinline")}));
      });
      buildRowCompareBody(rewriter, loc, cmpFn, storageHelper, sortOp.getSortBy(), &sortOp.getRegion().front());
      // Generic buffer<i8> signatures (shared across row types); cast at the call site.
      auto flatFn = deviceFns(rewriter).GrowingBufferAsFlat();
      auto sortFn = deviceFns(rewriter).SortFlatSingle(cmpFuncType);
      mlir::Value flat = rewriter.create<mlir::func::CallOp>(loc, flatFn, mlir::ValueRange{adaptor.getToSort()}).getResult(0);
      mlir::Value ts = rewriter.create<util::SizeOfOp>(loc, rewriter.getIndexType(), storageHelper.getStorageType());
      mlir::Value tsI32 = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getI32Type(), ts);
      mlir::Value cmpPtr = rewriter.create<mlir::func::ConstantOp>(loc, cmpFuncType, SymbolRefAttr::get(rewriter.getStringAttr(cmpFn.getSymName())));
      rewriter.create<mlir::func::CallOp>(loc, sortFn, mlir::ValueRange{flat, tsI32, cmpPtr});
      mlir::Value typedFlat = rewriter.create<util::BufferCastOp>(loc, typeConverter->convertType(sortOp.getType()), flat);
      rewriter.replaceOp(sortOp, typedFlat);
      return mlir::success();
   }
};

class SortLoweringGPU : public SubOpConversionPattern<subop::CreateSortedViewOp> {
   public:
   using SubOpConversionPattern<subop::CreateSortedViewOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::CreateSortedViewOp sortOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      static size_t id = 0;
      auto loc = sortOp.getLoc();
      auto* ctxt = sortOp.getContext();
      auto bufferType = mlir::cast<subop::BufferType>(sortOp.getToSort().getType());
      EntryStorageHelper storageHelper(sortOp, bufferType.getMembers(), bufferType.hasLock(), typeConverter);
      gpu::GPUModuleOp gpuModule = rewriter.getGPUModule();
      mlir::func::FuncOp cmpFn;
      auto cmpFuncType = mlir::FunctionType::get(ctxt, {rewriter.getI8PtrType(), rewriter.getI8PtrType()}, {rewriter.getI1Type()});
      // The row sort: one cooperative kernel (sortGrowingBufferCoop, grid.sync() between its phases),
      // or without kGpuGridSync a flatten kernel followed by the other phases as dispatches
      // (GpuRowSort.h).
      const bool dispatchedSort = !kGpuGridSync;
      rewriter.atStartOf(gpuModule.getBody(), [&](SubOpRewriter& rewriter) {
         cmpFn = rewriter.create<mlir::func::FuncOp>(loc, "sort_compare_" + std::to_string(id++), cmpFuncType);
      });

      buildRowCompareBody(rewriter, loc, cmpFn, storageHelper, sortOp.getSortBy(), &sortOp.getRegion().front());

      // Compute extended-context field indices before any kernel body work. Appended to the step
      // context: [sorted rows, spare rows] for the sort kernel, [flat rows] for the flatten that
      // starts the dispatched sort.
      size_t extraFieldIdx = rewriter.getNumStepParams();
      llvm::SmallVector<mlir::Type> extraTypes(dispatchedSort ? 1 : 2, rewriter.getI8PtrType());
      auto extTupleType = rewriter.getStepParamsTupleTypeWithExtras(extraTypes);
      auto extTupleRefType = util::RefType::get(ctxt, extTupleType);

      rewriter.inGPUKernelBody([&](SubOpRewriter& rewriter) {
         mlir::Value contextI8Ptr = rewriter.loadGPUStepContext(loc, typeConverter);

         auto extContextRef = rewriter.create<util::GenericMemrefCastOp>(loc, extTupleRefType, contextI8Ptr);
         mlir::Value toSort = rewriter.getMapped(sortOp.getToSort());
         if (!dispatchedSort) {
            mlir::Value sortedPtr = rewriter.create<util::LoadElementOp>(loc, rewriter.getI8PtrType(), extContextRef, extraFieldIdx);
            mlir::Value sparePtr = rewriter.create<util::LoadElementOp>(loc, rewriter.getI8PtrType(), extContextRef, extraFieldIdx + 1);
            mlir::Value cmpFnPtr = rewriter.create<mlir::func::ConstantOp>(loc, cmpFuncType, FlatSymbolRefAttr::get(ctxt, cmpFn.getSymName()));
            rewriter.create<mlir::func::CallOp>(loc, deviceFns(rewriter).sortGrowingBufferCoop(cmpFuncType), mlir::ValueRange{toSort, cmpFnPtr, sortedPtr, sparePtr});
         } else {
            mlir::Value flat = rewriter.create<util::LoadElementOp>(loc, rewriter.getI8PtrType(), extContextRef, extraFieldIdx);
            rewriter.create<mlir::func::CallOp>(loc, deviceFns(rewriter).sortFlattenSegments(), mlir::ValueRange{toSort, flat});
         }
      });
      rewriter.finalizeAndLaunchGPUKernel(loc);
      // [Main zone] The GrowingBuffer (adaptor.getToSort()) is in device memory.
      // Fetch its totalLen. The GrowingBuffer's first member is its
      // FlexibleBuffer, so totalLen sits at the FlexibleBuffer's own offset, which follows the
      // device runtime's struct layout.
      auto gbDevI8 = rewriter.create<util::GenericMemrefCastOp>(loc, rewriter.getI8PtrType(), adaptor.getToSort());
      auto totalLenByteOff = rewriter.create<mlir::arith::ConstantIndexOp>(loc, gpuRT::FlexibleBuffer::totalLenOffset());
      auto totalLenDevPtr = rewriter.create<util::ArrayElementPtrOp>(loc, rewriter.getI8PtrType(), gbDevI8, totalLenByteOff);
      mlir::Value nI32 = rewriter.readI32FromDevice(loc, totalLenDevPtr);
      auto numElems = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), nI32);

      auto entryType = storageHelper.getStorageType();
      auto typeSize = rewriter.create<util::SizeOfOp>(loc, rewriter.getIndexType(), entryType);
      auto totalBytes = rewriter.create<arith::MulIOp>(loc, numElems, typeSize);

      // Pre-allocate device buffer for sorted output and pass via extended context.
      mlir::Value outDataDevPtr = rt::DeviceMemoryFuncs::getPtrForArray(rewriter, loc)({totalBytes})[0];
      mlir::Value stream = rt::DeviceMemoryFuncs::getThreadStream(rewriter, loc)({})[0];
      // block=-1 asks mgpuLaunchKernel to auto-size the block to the largest that fits THIS
      // kernel's register footprint via cuOccupancyMaxPotentialBlockSize (a heavy German-string
      // comparator gets a smaller, safe block instead of a hardcoded 1024 that could hit
      // CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES). The kernel reads blockDim.x at runtime.
      mlir::Value blockSize = rewriter.create<arith::ConstantIntOp>(loc, -1, 32);
      mlir::Value gridBlocks = rt::DeviceMemoryFuncs::getSMCount(rewriter, loc)({})[0]; // i32
      if (dispatchedSort) {
         // The step kernel flattens; the other phases follow as dispatches. The levels alternate
         // between the two buffers, so the sort starts in the one that makes the last level write
         // the output.
         mlir::Value spare = rt::DeviceMemoryFuncs::getPtrForArray(rewriter, loc)({totalBytes})[0];
         mlir::Value typeSizeI32 = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), typeSize);
         GpuRowSort rowSort(rewriter, loc, cmpFn, typeSizeI32, stream);
         mlir::Value levelBit = rewriter.create<arith::AndIOp>(loc, rowSort.numMergeLevels(nI32), rewriter.create<arith::ConstantIntOp>(loc, 1, 32));
         mlir::Value evenLevels = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, levelBit, rewriter.create<arith::ConstantIntOp>(loc, 0, 32));
         mlir::Value rows = rewriter.create<arith::SelectOp>(loc, evenLevels, outDataDevPtr, spare);
         mlir::Value other = rewriter.create<arith::SelectOp>(loc, evenLevels, spare, outDataDevPtr);
         mlir::Value context = rewriter.storeGPUStepContext(loc, {rows});
         rewriter.callGPUStepWrapper(loc, context, gridBlocks, blockSize, stream);
         rowSort.sortRows(rows, other, nI32);
         auto outDataDevTyped = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(ctxt, storageHelper.getStorageType()), outDataDevPtr);
         rewriter.replaceOpWithNewOp<util::BufferCreateOp>(sortOp, typeConverter->convertType(sortOp.getType()), outDataDevTyped, numElems);
         return mlir::success();
      }

      // One block per SM, all co-resident (any launchable block fits at least once per SM), as
      // grid.sync() requires: a cooperative launch.
      mlir::Value spareDevPtr = rt::DeviceMemoryFuncs::getPtrForArray(rewriter, loc)({totalBytes})[0];
      mlir::Value context = rewriter.storeGPUStepContext(loc, {outDataDevPtr, spareDevPtr});
      rewriter.callGPUStepWrapper(loc, context, gridBlocks, blockSize, stream, /*cooperative=*/true);

      // Kernel done; copy sorted data from device buffer to CPU
      auto storageType = storageHelper.getStorageType();
      auto storageRefTy = util::RefType::get(ctxt, storageType);
      auto outDataDevTyped = rewriter.create<util::GenericMemrefCastOp>(loc, storageRefTy, outDataDevPtr);
      rewriter.replaceOpWithNewOp<util::BufferCreateOp>(sortOp, typeConverter->convertType(sortOp.getType()), outDataDevTyped, numElems);
      return mlir::success();
   }
};

void populateSortedViewPatternsCPU(PatternRegistrar& patterns) {
   patterns.add<SortLowering>();
   patterns.add<ScanRefsSortedViewLowering>();
}
void populateSortedViewPatternsGPU(PatternRegistrar& patterns) {
   patterns.add<SortLoweringGPUInKernel>(); // per-partition (window) sort; must precede SortLoweringGPU
   patterns.add<SortLoweringGPU>();
   patterns.add<ScanRefsSortedViewLoweringGPU>();
}

} // namespace lingodb::compiler::subop_to_cf
