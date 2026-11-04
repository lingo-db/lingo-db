// Heaps (TopK): create, materialize, scan, merge, and the device comparator.
#include "../DeviceFunctions.h"
#include "../GpuRowSort.h"
#include "../Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

class CreateHeapLowering : public SubOpConversionPattern<subop::CreateHeapOp> {
   public:
   using SubOpConversionPattern<subop::CreateHeapOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::CreateHeapOp heapOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      static size_t id = 0;
      auto heapType = heapOp.getType();
      auto ptrType = util::RefType::get(getContext(), IntegerType::get(getContext(), 8));
      // GPU: capture the comparator region (clone of this op) so the device insert/merge/sort
      // kernels can rebuild it as a device function (they live in other execution steps).
      if (auto topkIdAttr = heapOp->getAttrOfType<mlir::IntegerAttr>("topk_id")) {
         rewriter.getQueryState().captureHeapComparator(topkIdAttr.getInt(), heapOp);
      }
      EntryStorageHelper storageHelper(heapOp, heapType.getMembers(), heapType.hasLock(), typeConverter);
      ModuleOp parentModule = heapOp->getParentOfType<ModuleOp>();
      mlir::TupleType elementType = storageHelper.getStorageType();
      auto loc = heapOp.getLoc();
      mlir::func::FuncOp funcOp;
      rewriter.atStartOf(parentModule.getBody(), [&](SubOpRewriter& rewriter) {
         funcOp = rewriter.create<mlir::func::FuncOp>(parentModule.getLoc(), "heap_compare" + std::to_string(id++), mlir::FunctionType::get(getContext(), TypeRange({ptrType, ptrType}), TypeRange(rewriter.getI1Type())));
      });
      buildRowCompareBody(rewriter, loc, funcOp, storageHelper, heapOp.getSortBy(), &heapOp.getRegion().front());
      Value typeSize = rewriter.create<util::SizeOfOp>(loc, rewriter.getIndexType(), elementType);
      Value maxElements = rewriter.create<mlir::arith::ConstantIndexOp>(loc, heapType.getMaxElements());
      Value functionPointer = rewriter.create<mlir::func::ConstantOp>(loc, funcOp.getFunctionType(), SymbolRefAttr::get(rewriter.getStringAttr(funcOp.getSymName())));
      auto heap = rt::Heap::create(rewriter, loc)({maxElements, typeSize, functionPointer})[0];
      rewriter.replaceOp(heapOp, heap);
      return mlir::success();
   }
};

class MergeThreadLocalHeap : public SubOpConversionPattern<subop::MergeOp> {
   public:
   using SubOpConversionPattern<subop::MergeOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::MergeOp mergeOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      if (!mlir::isa<subop::HeapType>(mergeOp.getType())) return mlir::failure();
      mlir::Value merged = rt::Heap::merge(rewriter, mergeOp->getLoc())(adaptor.getThreadLocal())[0];
      rewriter.replaceOp(mergeOp, merged);
      return mlir::success();
   }
};

class ScanRefsHeapLowering : public SubOpConversionPattern<subop::ScanRefsOp> {
   public:
   using SubOpConversionPattern<subop::ScanRefsOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanRefsOp scanOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto heapType = mlir::dyn_cast_or_null<subop::HeapType>(scanOp.getState().getType());
      if (!heapType) return failure();
      ColumnMapping mapping;
      auto loc = scanOp->getLoc();
      EntryStorageHelper storageHelper(scanOp, heapType.getMembers(), heapType.hasLock(), typeConverter);
      mlir::TupleType elementType = storageHelper.getStorageType();
      auto buffer = rt::Heap::getBuffer(rewriter, scanOp->getLoc())({adaptor.getState()})[0];
      auto castedBuffer = rewriter.create<util::BufferCastOp>(loc, util::BufferType::get(rewriter.getContext(), elementType), buffer);
      auto start = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 0);
      auto end = rewriter.create<util::BufferGetLen>(loc, rewriter.getIndexType(), castedBuffer);
      auto c1 = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 1);
      auto forOp = rewriter.create<mlir::scf::ForOp>(loc, start, end, c1, mlir::ValueRange{});
      rewriter.atStartOf(forOp.getBody(), [&](SubOpRewriter& rewriter) {
         auto currElementPtr = rewriter.create<util::BufferGetElementRef>(loc, util::RefType::get(elementType), castedBuffer, forOp.getInductionVar());
         mapping.define(scanOp.getRef(), currElementPtr);
         rewriter.replaceTupleStream(scanOp, mapping);
      });

      return success();
   }
};

class MaterializeHeapLowering : public SubOpTupleStreamConsumerConversionPattern<subop::MaterializeOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::MaterializeOp>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::MaterializeOp materializeOp) const override {
      auto heapType = mlir::dyn_cast_or_null<subop::HeapType>(materializeOp.getState().getType());
      if (!heapType) return failure();
      return success();
   }

   void rewrite(subop::MaterializeOp materializeOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto heapType = mlir::cast<subop::HeapType>(materializeOp.getState().getType());
      EntryStorageHelper storageHelper(materializeOp, heapType.getMembers(), heapType.hasLock(), typeConverter);
      mlir::Value ref;
      rewriter.atStartOf(&rewriter.getCurrentStreamLoc()->getParentOfType<mlir::func::FuncOp>().getFunctionBody().front(), [&](SubOpRewriter& rewriter) {
         ref = rewriter.create<util::AllocaOp>(materializeOp->getLoc(), util::RefType::get(storageHelper.getStorageType()), mlir::Value());
      });
      storageHelper.storeFromColumns(materializeOp.getMapping(), mapping, ref, rewriter, materializeOp->getLoc());
      rt::Heap::insert(rewriter, materializeOp->getLoc())({adaptor.getState(), ref});
      rewriter.eraseOp(materializeOp);
   }
};

// Rebuild the heap comparator (captured by topk_id from the CreateHeapOp in CreateHeapLowering)
// as a device function (i8*,i8*)->i1 in the current GPU module, cached per query. Mirrors the
// host heap_compare build but lands in the gpu.module so the insert/merge/sort kernels can take
// its pointer (via func.constant), like the eqFn/combineFn of mergeFragmentsToHT.
mlir::func::FuncOp buildHeapCompareDeviceFn(int64_t topkId, SubOpRewriter& rewriter, mlir::TypeConverter* typeConverter, mlir::Location loc) {
   // One GPU module per execution step, so build (or look up) the comparator per-module.
   mlir::gpu::GPUModuleOp gpuModule = rewriter.getGPUModule();
   std::string name = "heap_cmp_dev_" + std::to_string(topkId);
   if (auto existing = gpuModule.lookupSymbol<mlir::func::FuncOp>(name)) return existing;
   // Fresh clone of the captured CreateHeapOp so the (consuming) inline can run once per module
   // without exhausting the pristine capture. The clone is owned by the query state.
   auto freshCreate = rewriter.getQueryState().cloneHeapComparator(topkId);
   auto* freshClone = freshCreate.getOperation();
   auto heapType = freshCreate.getType();
   auto* ctxt = rewriter.getContext();
   auto ptrType = util::RefType::get(ctxt, IntegerType::get(ctxt, 8));
   mlir::func::FuncOp fn;
   rewriter.atStartOf(gpuModule.getBody(), [&](SubOpRewriter& rewriter) {
      fn = rewriter.create<mlir::func::FuncOp>(loc, name, mlir::FunctionType::get(ctxt, TypeRange({ptrType, ptrType}), TypeRange(rewriter.getI1Type())));
      // Keep the comparator a real (indirect-called) device function: it is passed by pointer to
      // the HeapInsert/Merge/Sort runtime. Without noinline the JIT devirtualizes the constant
      // pointer and inlines it into the kernel — a heavy string comparator (createVarLen32 + bloom
      // tables) then blows the per-thread register limit (CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES).
      fn->setAttr("passthrough", mlir::ArrayAttr::get(ctxt, {mlir::StringAttr::get(ctxt, "noinline")}));
   });
   EntryStorageHelper storageHelper(freshClone, heapType.getMembers(), heapType.hasLock(), typeConverter);
   buildRowCompareBody(rewriter, loc, fn, storageHelper, freshCreate.getSortBy(), &freshCreate.getRegion().front());
   return fn;
}

// TopK: insert each scanned tuple into the (kernel-local, per-block) device heap. Mirrors the
// CPU MaterializeHeapLowering, but allocates the entry scratch once at kernel entry and calls
// the device HeapInsert with the rebuilt comparator pointer.
class MaterializeHeapLoweringGPU : public SubOpTupleStreamConsumerConversionPattern<subop::MaterializeOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::MaterializeOp>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::MaterializeOp materializeOp) const override {
      return mlir::isa<subop::HeapType>(materializeOp.getState().getType()) ? mlir::success() : mlir::failure();
   }
   void rewrite(subop::MaterializeOp materializeOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto loc = materializeOp->getLoc();
      auto heapType = mlir::cast<subop::HeapType>(materializeOp.getState().getType());
      EntryStorageHelper storageHelper(materializeOp, heapType.getMembers(), heapType.hasLock(), typeConverter);
      // One scratch entry per kernel (NOT per tuple — a per-iteration alloca would grow the stack).
      // Also a per-thread cached eviction threshold + valid flag for the TopK pre-filter (see
      // TopKHeap::insertCached): a row below this thread's last-seen heap root is dropped with a
      // register comparison, skipping the heap lock entirely. Allocated once at kernel entry (= one
      // private slot per thread); the flag starts invalid so the first rows go through the lock.
      mlir::Value ref, cache, haveFlag;
      rewriter.atStartOf(rewriter.getGPUKernelBody(), [&](SubOpRewriter& rewriter) {
         ref = rewriter.create<util::AllocaOp>(loc, util::RefType::get(storageHelper.getStorageType()), mlir::Value());
         cache = rewriter.create<util::AllocaOp>(loc, util::RefType::get(storageHelper.getStorageType()), mlir::Value());
         haveFlag = rewriter.create<util::AllocaOp>(loc, util::RefType::get(rewriter.getI32Type()), mlir::Value());
         rewriter.create<util::StoreOp>(loc, rewriter.create<mlir::arith::ConstantIntOp>(loc, 0, 32), haveFlag, mlir::Value());
      });
      storageHelper.storeFromColumns(materializeOp.getMapping(), mapping, ref, rewriter, loc);
      int64_t topkId = materializeOp->getAttrOfType<mlir::IntegerAttr>("topk_id").getInt();
      mlir::func::FuncOp cmpFn = buildHeapCompareDeviceFn(topkId, rewriter, typeConverter, loc);
      auto cmpFnType = cmpFn.getFunctionType();
      auto heapInsertFn = deviceFns(rewriter).HeapInsert(cmpFnType);
      mlir::Value cmpPtr = rewriter.create<mlir::func::ConstantOp>(loc, cmpFnType, SymbolRefAttr::get(rewriter.getStringAttr(cmpFn.getSymName())));
      mlir::Value heapI8 = rewriter.create<util::GenericMemrefCastOp>(loc, rewriter.getI8PtrType(), adaptor.getState());
      mlir::Value refI8 = rewriter.create<util::GenericMemrefCastOp>(loc, rewriter.getI8PtrType(), ref);
      mlir::Value cacheI8 = rewriter.create<util::GenericMemrefCastOp>(loc, rewriter.getI8PtrType(), cache);
      rewriter.create<mlir::func::CallOp>(loc, heapInsertFn, mlir::ValueRange{heapI8, refI8, cmpPtr, cacheI8, haveFlag});
      rewriter.eraseOp(materializeOp);
   }
};

// TopK read-out: sort the TopKGather's rows (HeapSortToBufferCoop, or without kGpuGridSync the
// row-sort dispatches before the kernel) and emit the first K to the downstream stream.
class ScanRefsHeapLoweringGPU : public SubOpConversionPattern<subop::ScanRefsOp> {
   public:
   using SubOpConversionPattern<subop::ScanRefsOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanRefsOp scanOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto heapType = mlir::dyn_cast_or_null<subop::HeapType>(scanOp.getState().getType());
      if (!heapType) return failure();
      auto loc = scanOp->getLoc();
      EntryStorageHelper storageHelper(scanOp, heapType.getMembers(), heapType.hasLock(), typeConverter);
      mlir::Type storageType = storageHelper.getStorageType();
      int64_t topkId = scanOp->getAttrOfType<mlir::IntegerAttr>("topk_id").getInt();
      // Without kGpuGridSync the gathered rows are sorted by dispatches before this kernel, which
      // finds the sorted rows in an extra step-context slot.
      size_t sortedFieldIdx = rewriter.getNumStepParams();
      auto extContextRefType = util::RefType::get(rewriter.getContext(), rewriter.getStepParamsTupleTypeWithExtras({rewriter.getI8PtrType()}));
      mlir::func::FuncOp cmpFn;
      rewriter.inGPUKernelBody([&](SubOpRewriter& rewriter) {
         mlir::Value contextI8Ptr = rewriter.loadGPUStepContext(loc, typeConverter);

         cmpFn = buildHeapCompareDeviceFn(topkId, rewriter, typeConverter, loc);
         auto cmpFnType = cmpFn.getFunctionType();
         auto countFn = deviceFns(rewriter).HeapCount();
         mlir::Value heapI8 = rewriter.create<util::GenericMemrefCastOp>(loc, rewriter.getI8PtrType(), rewriter.getMapped(scanOp.getState()));
         // The merge gathered all survivors (unordered) into the global heap. They are sorted into a
         // fresh buffer (here by HeapSortToBufferCoop; without kGpuGridSync by the dispatches before
         // this kernel), of which one warp emits the first K. The Arrow appenders are
         // warp-cooperative and rank-ordered, so one warp striding the sorted buffer in lane order
         // preserves ORDER BY order.
         mlir::Value sortedBuf;
         if (kGpuGridSync) {
            mlir::Value cmpPtr = rewriter.create<mlir::func::ConstantOp>(loc, cmpFnType, SymbolRefAttr::get(rewriter.getStringAttr(cmpFn.getSymName())));
            sortedBuf = rewriter.create<mlir::func::CallOp>(loc, deviceFns(rewriter).HeapSortToBufferCoop(cmpFnType), mlir::ValueRange{heapI8, cmpPtr}).getResult(0);
         } else {
            auto extContext = rewriter.create<util::GenericMemrefCastOp>(loc, extContextRefType, contextI8Ptr);
            sortedBuf = rewriter.create<util::LoadElementOp>(loc, rewriter.getI8PtrType(), extContext, sortedFieldIdx);
         }
         mlir::Value countI32 = rewriter.create<mlir::func::CallOp>(loc, countFn, mlir::ValueRange{heapI8}).getResult(0);
         mlir::Value count = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getIndexType(), countI32);
         mlir::Value kLimit = rewriter.create<mlir::arith::ConstantIndexOp>(loc, heapType.getMaxElements());
         mlir::Value emitCount = rewriter.create<mlir::arith::MinUIOp>(loc, count, kLimit); // top K
         mlir::Value tsIdx = rewriter.create<util::SizeOfOp>(loc, rewriter.getIndexType(), storageType);
         mlir::Value tid = rewriter.create<mlir::gpu::ThreadIdOp>(loc, mlir::gpu::Dimension::x);
         // The sort (HeapSortToBufferCoop) is now a MULTI-BLOCK cooperative tile sort, so it scales
         // across all SMs. The MATERIALIZE, however, must stay one warp of one block: the result
         // appenders are rank-ordered within a warp, so a single warp striding the sorted buffer
         // 32-wide preserves ORDER BY order. Guard it to block 0 / warp 0 (blockIdx==0 && tid<32,
         // stride 32) -- the other blocks only accelerated the sort, they must not re-emit the rows.
         mlir::Value warp32 = rewriter.create<mlir::arith::ConstantIndexOp>(loc, kGpuWarpSize);
         mlir::Value isWarp0 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, tid, warp32);
         mlir::Value bidx = rewriter.create<mlir::gpu::BlockIdOp>(loc, mlir::gpu::Dimension::x);
         mlir::Value zeroIdx = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 0);
         mlir::Value isBlock0 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, bidx, zeroIdx);
         isWarp0 = rewriter.create<mlir::arith::AndIOp>(loc, isWarp0, isBlock0);
         auto ifWarp0 = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{}, isWarp0, /*withElseRegion=*/false);
         rewriter.atStartOf(&ifWarp0.getThenRegion().front(), [&](SubOpRewriter& rewriter) {
            auto forOp = rewriter.create<mlir::scf::ForOp>(loc, tid, emitCount, warp32, mlir::ValueRange{});
            rewriter.atStartOf(forOp.getBody(), [&](SubOpRewriter& rewriter) {
               mlir::Value byteOff = rewriter.create<mlir::arith::MulIOp>(loc, forOp.getInductionVar(), tsIdx);
               mlir::Value elemI8 = rewriter.create<util::ArrayElementPtrOp>(loc, rewriter.getI8PtrType(), sortedBuf, byteOff);
               mlir::Value elemRef = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(storageType), elemI8);
               ColumnMapping mapping;
               mapping.define(scanOp.getRef(), elemRef);
               if (kGpuRowIndexedResultTable && feedsResultTableOneToOne(scanOp.getRes())) rewriter.sortedViewEmit.rowIndex = forOp.getInductionVar();
               rewriter.replaceTupleStream(scanOp, mapping);
            });
         });
      });
      rewriter.finalizeAndLaunchGPUKernel(loc);
      mlir::Value stream = rt::DeviceMemoryFuncs::getThreadStream(rewriter, loc)({})[0];
      mlir::Value context;
      if (kGpuGridSync) {
         context = rewriter.storeGPUStepContext(loc);
      } else {
         mlir::Value gather = rewriter.create<util::GenericMemrefCastOp>(loc, rewriter.getI8PtrType(), adaptor.getState());
         mlir::Value typeSize = rewriter.create<mlir::arith::IndexCastOp>(loc, rewriter.getI32Type(), rewriter.create<util::SizeOfOp>(loc, rewriter.getIndexType(), storageType));
         context = rewriter.storeGPUStepContext(loc, {GpuRowSort(rewriter, loc, cmpFn, typeSize, stream).sortGather(gather)});
      }
      // The sort (HeapSortToBufferCoop) is a multi-block cooperative tile sort whose grid.sync needs a
      // cooperative launch with every block co-resident: grid = #SMs (any launchable block fits >=1
      // per SM, so the grid barrier cannot deadlock), block = -1 so mgpu auto-sizes to the largest
      // block that fits this kernel's register/shared footprint (the 32KB tile + string comparator).
      // The materialize is guarded to block 0 / warp 0 (see kernel zone), so ORDER BY order holds.
      mlir::Value gridBlocks = rt::DeviceMemoryFuncs::getSMCount(rewriter, loc)({})[0];
      mlir::Value blockAuto = rewriter.create<arith::ConstantIntOp>(loc, -1, 32);
      rewriter.callGPUStepWrapper(loc, context, gridBlocks, blockAuto, stream, /*cooperative=*/kGpuGridSync);
      return success();
   }
};

void populateHeapPatternsCPU(PatternRegistrar& patterns) {
   patterns.add<CreateHeapLowering>();
   patterns.add<ScanRefsHeapLowering>();
   patterns.add<MaterializeHeapLowering>();
   patterns.add<MergeThreadLocalHeap>();
}
void populateHeapPatternsGPU(PatternRegistrar& patterns) {
   // Heap (TopK): CreateHeapOp lives on a CPU step (the CPU pattern captures the comparator); on the
   // GPU the heap is built (insert), merged, and read out by the device-heap patterns below. Do NOT
   // register the CPU Materialize/ScanRefs heap patterns here.
   patterns.add<CreateHeapLowering>();
   patterns.add<MergeThreadLocalHeap>();
   patterns.add<MaterializeHeapLoweringGPU>();
   patterns.add<ScanRefsHeapLoweringGPU>();
}

} // namespace lingodb::compiler::subop_to_cf
