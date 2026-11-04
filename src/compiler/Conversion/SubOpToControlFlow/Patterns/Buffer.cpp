// Buffers (growing buffers / vectors): create, materialize, iterate, merge.
#include "../DeviceFunctions.h"
#include "../Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

class CreateThreadLocalBufferLowering : public SubOpConversionPattern<subop::GenericCreateOp> {
   public:
   using SubOpConversionPattern<subop::GenericCreateOp>::SubOpConversionPattern;
   LogicalResult matchAndRewrite(subop::GenericCreateOp createOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto threadLocalType = mlir::dyn_cast_or_null<subop::ThreadLocalType>(createOp.getType());
      if (!threadLocalType) return failure();
      auto bufferType = mlir::dyn_cast_or_null<subop::BufferType>(threadLocalType.getWrapped());
      if (!bufferType) return failure();
      auto loc = createOp->getLoc();
      EntryStorageHelper storageHelper(createOp, bufferType.getMembers(), bufferType.hasLock(), typeConverter);
      auto elementType = storageHelper.getStorageType();
      auto typeSize = rewriter.create<util::SizeOfOp>(loc, rewriter.getIndexType(), elementType);
      mlir::Value vector = rt::GrowingBuffer::createThreadLocal(rewriter, loc)({typeSize})[0];
      rewriter.replaceOp(createOp, vector);
      return mlir::success();
   }
};

class CreateBufferLowering : public SubOpConversionPattern<subop::GenericCreateOp> {
   public:
   using SubOpConversionPattern<subop::GenericCreateOp>::SubOpConversionPattern;
   LogicalResult matchAndRewrite(subop::GenericCreateOp createOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto bufferType = mlir::dyn_cast_or_null<subop::BufferType>(createOp.getType());
      if (!bufferType) return failure();
      const bool usedForGPU = isMovedToDevice(createOp);
      auto loc = createOp->getLoc();
      EntryStorageHelper storageHelper(createOp, bufferType.getMembers(), bufferType.hasLock(), typeConverter);
      auto elementType = storageHelper.getStorageType();
      Value initialCapacity = rewriter.create<arith::ConstantIndexOp>(loc, createOp->hasAttr("initial_capacity") ? mlir::cast<mlir::IntegerAttr>(createOp->getAttr("initial_capacity")).getInt() : kDefaultBufferCapacity);
      auto typeSize = rewriter.create<util::SizeOfOp>(loc, rewriter.getIndexType(), elementType);
      mlir::Value vector;
      // A window operator's per-partition buffer is created INSIDE the lookup_or_insert init
      // region (one buffer per hash-table group). During that nested inline the op has no
      // func::FuncOp ancestor yet, so nothing can be hoisted to the function entry. On the GPU
      // this create runs inside the kernel: allocate + construct the GrowingBuffer on the device.
      auto parentFunc = createOp->getParentOfType<mlir::func::FuncOp>();
      if (rewriter.emitsDeviceCode()) {
         auto createFn = deviceFns(rewriter).GrowingBufferCreate();
         Value capI32 = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getI32Type(), initialCapacity);
         Value typeSizeI32 = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getI32Type(), typeSize);
         vector = rewriter.create<mlir::func::CallOp>(loc, createFn, mlir::ValueRange{capI32, typeSizeI32}).getResult(0);
         rewriter.replaceOp(createOp, vector);
         return mlir::success();
      }
      auto atFuncEntryOrHere = [&](const std::function<void(SubOpRewriter&)>& fn) {
         if (parentFunc) {
            rewriter.atStartOf(&parentFunc.getBody().front(), fn);
         } else {
            fn(rewriter);
         }
      };
      if (usedForGPU) {
         // If we are on CPU -> properly construct the class by setting *plain class members*, no heap allocations within class.
         atFuncEntryOrHere([&](SubOpRewriter& rewriter) {
            auto classSize = rewriter.create<mlir::arith::ConstantIndexOp>(loc, gpuGrowingBufferSize);
            vector = rewriter.create<util::AllocOp>(loc, rewriter.getI8PtrType(), classSize);
         });
         rt::DeviceMemoryFuncs::initializeGrowingBufferOnCPU(rewriter, loc)({vector, initialCapacity, typeSize});
      } else {
         mlir::Value allocator;
         atFuncEntryOrHere([&](SubOpRewriter& rewriter) {
            if (createOp->hasAttrOfType<mlir::IntegerAttr>("group")) {
               Value groupId = rewriter.create<arith::ConstantIndexOp>(loc, mlir::cast<mlir::IntegerAttr>(createOp->getAttr("group")).getInt());
               allocator = rt::GrowingBufferAllocator::getGroupAllocator(rewriter, loc)({groupId})[0];
            } else {
               allocator = rt::GrowingBufferAllocator::getDefaultAllocator(rewriter, loc)({})[0];
            }
         });
         vector = rt::GrowingBuffer::create(rewriter, loc)({allocator, typeSize, initialCapacity})[0];
      }
      rewriter.replaceOp(createOp, vector);
      return mlir::success();
   }
};

namespace {
void implementBufferIterationRuntime(bool parallel, mlir::Value bufferIterator, mlir::Type entryType, mlir::Location loc, SubOpRewriter& rewriter, mlir::TypeConverter& typeConverter, mlir::Operation* op, std::function<void(SubOpRewriter& rewriter, mlir::Value)> fn) {
   auto* ctxt = rewriter.getContext();
   ModuleOp parentModule = bufferIterator.getDefiningOp()->getParentOfType<ModuleOp>();
   mlir::func::FuncOp funcOp;
   static size_t funcIds;
   auto ptrType = util::RefType::get(ctxt, IntegerType::get(ctxt, 8));
   auto plainBufferType = util::BufferType::get(ctxt, mlir::IntegerType::get(ctxt, 8));
   rewriter.atStartOf(parentModule.getBody(), [&](SubOpRewriter& rewriter) {
      funcOp = rewriter.create<mlir::func::FuncOp>(parentModule.getLoc(), "scan_buffer_func" + std::to_string(funcIds++), mlir::FunctionType::get(ctxt, TypeRange{plainBufferType, ptrType}, TypeRange()));
   });
   auto* funcBody = new Block;
   mlir::Value buffer = funcBody->addArgument(plainBufferType, loc);
   mlir::Value contextPtr = funcBody->addArgument(ptrType, loc);
   funcOp.getBody().push_back(funcBody);
   auto ptr = rewriter.storeStepRequirements();
   rewriter.atStartOf(funcBody, [&](SubOpRewriter& rewriter) {
      auto guard = rewriter.loadStepRequirements(contextPtr, &typeConverter);
      auto castedBuffer = rewriter.create<util::BufferCastOp>(loc, util::BufferType::get(rewriter.getContext(), entryType), buffer);
      auto start = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 0);
      auto end = rewriter.create<util::BufferGetLen>(loc, rewriter.getIndexType(), castedBuffer);
      auto c1 = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 1);
      auto forOp = rewriter.create<mlir::scf::ForOp>(loc, start, end, c1, mlir::ValueRange{});
      rewriter.atStartOf(forOp.getBody(), [&](SubOpRewriter& rewriter) {
         auto currElementPtr = rewriter.create<util::BufferGetElementRef>(loc, util::RefType::get(entryType), castedBuffer, forOp.getInductionVar());
         fn(rewriter, currElementPtr);
      });
      rewriter.create<mlir::func::ReturnOp>(loc);
   });
   Value functionPointer = rewriter.create<mlir::func::ConstantOp>(loc, funcOp.getFunctionType(), SymbolRefAttr::get(rewriter.getStringAttr(funcOp.getSymName())));
   Value parallelConst = rewriter.create<mlir::arith::ConstantIntOp>(loc, parallel, rewriter.getI1Type());
   rt::BufferIterator::iterate(rewriter, loc)({bufferIterator, parallelConst, functionPointer, ptr});
}
} // namespace

void implementBufferIteration(bool parallel, mlir::Value bufferIterator, mlir::Type entryType, mlir::Location loc, SubOpRewriter& rewriter, mlir::TypeConverter& typeConverter, mlir::Operation* op, std::function<void(SubOpRewriter& rewriter, mlir::Value)> fn) {
   implementBufferIterationRuntime(parallel, bufferIterator, entryType, loc, rewriter, typeConverter, op, fn);
}

class ScanRefsVectorLowering : public SubOpConversionPattern<subop::ScanRefsOp> {
   public:
   using SubOpConversionPattern<subop::ScanRefsOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanRefsOp scanOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto bufferType = mlir::dyn_cast_or_null<subop::BufferType>(scanOp.getState().getType());
      if (!bufferType) return failure();
      ColumnMapping mapping;
      auto elementType = EntryStorageHelper(scanOp, bufferType.getMembers(), bufferType.hasLock(), typeConverter).getStorageType();

      auto iterator = rt::GrowingBuffer::createIterator(rewriter, scanOp->getLoc())(adaptor.getState())[0];
      implementBufferIteration(scanOp->hasAttr("parallel"), iterator, elementType, scanOp->getLoc(), rewriter, *typeConverter, scanOp.getOperation(), [&](SubOpRewriter& rewriter, mlir::Value ptr) {
         mapping.define(scanOp.getRef(), ptr);
         rewriter.replaceTupleStream(scanOp, mapping);
      });
      return success();
   }
};

class MergeThreadLocalBuffer : public SubOpConversionPattern<subop::MergeOp> {
   public:
   using SubOpConversionPattern<subop::MergeOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::MergeOp mergeOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      if (!mlir::isa<subop::BufferType>(mergeOp.getType())) return mlir::failure();
      mlir::Value merged = rt::GrowingBuffer::merge(rewriter, mergeOp->getLoc())(adaptor.getThreadLocal())[0];
      rewriter.replaceOp(mergeOp, merged);
      return mlir::success();
   }
};

class MaterializeVectorLowering : public SubOpTupleStreamConsumerConversionPattern<subop::MaterializeOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::MaterializeOp>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::MaterializeOp materializeOp) const override {
      auto kernelLocalStateType = mlir::dyn_cast_or_null<subop::KernelLocalType>(materializeOp.getState().getType());
      auto bufferType = mlir::dyn_cast_or_null<subop::BufferType>(materializeOp.getState().getType());
      if (kernelLocalStateType)
         bufferType = mlir::dyn_cast_or_null<subop::BufferType>(kernelLocalStateType.getWrapped());
      if (!bufferType) return failure();
      return success();
   }

   void rewrite(subop::MaterializeOp materializeOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto bufferType = mlir::dyn_cast_or_null<subop::BufferType>(materializeOp.getState().getType());
      if (auto kernelLocalStateType = mlir::dyn_cast_or_null<subop::KernelLocalType>(materializeOp.getState().getType()))
         bufferType = mlir::dyn_cast_or_null<subop::BufferType>(kernelLocalStateType.getWrapped());
      auto loc = materializeOp->getLoc();
      mlir::Value ref;
      EntryStorageHelper storageHelper(materializeOp, bufferType.getMembers(), bufferType.hasLock(), typeConverter);
      if (rewriter.emitsDeviceCode()) {
         // Warp-cooperative insert requires all active lanes to target the SAME buffer. That
         // holds exactly when the buffer enters from OUTSIDE the kernel, i.e. it is an argument
         // of the enclosing execution step: a global buffer is one object for every lane, and a
         // kernel-local one is replicated per warp/block and so is still uniform within a warp.
         // A buffer produced inside the step body -- the window operator's per-group buffer,
         // loaded from the group's hash-table entry -- differs per lane, so each thread must
         // append its row individually.
         //
         // Do NOT test the state's TYPE for KernelLocalType here: ExecutionStepOp always unwraps
         // ThreadLocal/KernelLocal wrappers when binding its block arguments (see the isThreadLocal
         // handling in ExecutionStepOp), so inside the body a kernel-local buffer is
         // indistinguishable by type from a global one and the test is dead -- it silently
         // demoted EVERY buffer materialize to the per-thread path (TPC-H q21: 10.4 -> 18.9ms).
         auto stateArg = mlir::dyn_cast<mlir::BlockArgument>(materializeOp.getState());
         bool warpUniform = stateArg && mlir::isa<subop::ExecutionStepOp>(stateArg.getOwner()->getParentOp());
         mlir::func::FuncOp insertDeviceFunc = (warpUniform ? deviceFns(rewriter).GrowingBufferInsertWarp() : deviceFns(rewriter).GrowingBufferInsertSingle());
         ref = rewriter.create<mlir::func::CallOp>(loc, insertDeviceFunc, mlir::ValueRange{adaptor.getState()}).getResult(0);
      } else {
         ref = rt::GrowingBuffer::insert(rewriter, materializeOp->getLoc())({adaptor.getState()})[0];
      }
      storageHelper.storeFromColumns(materializeOp.getMapping(), mapping, ref, rewriter, loc);
      rewriter.eraseOp(materializeOp);
   }
};

// Device scan of an intermediate GrowingBuffer (BufferType). Mirrors the table scan: each thread
// BLOCK work-steals a chunk (StealBatch over the buffer's chunk count) and its threads stride over
// the chunk's entries. Running the scan as a real device kernel (vs. the CPU rt::BufferIterator
// path) is what lets a GPU step's kernel-local aggregation (PreAggrHtFragment) be constructed in
// the kernel — the CPU path emitted the device fragment construct/rebind into a host callback.
class ScanRefsVectorLoweringGPU : public SubOpConversionPattern<subop::ScanRefsOp> {
   public:
   using SubOpConversionPattern<subop::ScanRefsOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanRefsOp scanOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto bufferType = mlir::dyn_cast_or_null<subop::BufferType>(scanOp.getState().getType());
      if (!bufferType) return failure();
      auto loc = scanOp->getLoc();
      auto i32 = rewriter.getI32Type();
      auto i8PtrTy = rewriter.getI8PtrType();
      mlir::Type storageType = EntryStorageHelper(scanOp, bufferType.getMembers(), bufferType.hasLock(), typeConverter).getStorageType();
      // Nested scan (this step's kernel already built, e.g. an EXISTS/anti-join scan over a
      // materialized buffer inside a nested execution step): inline a device loop over the
      // buffer's chunks/entries in the current kernel instead of building a second kernel.
      // Building another kernel (finalizeGPUKernel) would move the shared kernelBlock out of the
      // first kernel -> corruption. The current thread walks the whole buffer for its outer tuple
      // (nested-loop semantics). Unblocks TPC-H q11/q22.
      if (rewriter.isKernelFinalized()) {
         auto idxTy = rewriter.getIndexType();
         auto numChunksFn = deviceFns(rewriter).growingBufferNumChunks();
         auto chunkPtrFn = deviceFns(rewriter).growingBufferChunkPtr();
         auto chunkLenFn = deviceFns(rewriter).growingBufferChunkLen();
         mlir::Value bufI8 = rewriter.create<util::GenericMemrefCastOp>(loc, i8PtrTy, rewriter.getMapped(scanOp.getState()));
         mlir::Value numChunks = rewriter.create<mlir::func::CallOp>(loc, numChunksFn, mlir::ValueRange{bufI8}).getResult(0);
         mlir::Value numChunksIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, numChunks);
         mlir::Value zeroIdx = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 0);
         mlir::Value oneIdx = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 1);
         auto chunkLoop = rewriter.create<mlir::scf::ForOp>(loc, zeroIdx, numChunksIdx, oneIdx, mlir::ValueRange{});
         rewriter.atStartOf(chunkLoop.getBody(), [&](SubOpRewriter& rewriter) {
            mlir::Value cI32 = rewriter.create<mlir::arith::IndexCastOp>(loc, i32, chunkLoop.getInductionVar());
            mlir::Value chunkPtr = rewriter.create<mlir::func::CallOp>(loc, chunkPtrFn, mlir::ValueRange{bufI8, cI32}).getResult(0);
            mlir::Value chunkLen = rewriter.create<mlir::func::CallOp>(loc, chunkLenFn, mlir::ValueRange{bufI8, cI32}).getResult(0);
            mlir::Value chunkLenIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, idxTy, chunkLen);
            mlir::Value chunkTyped = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(storageType), chunkPtr);
            auto entryLoop = rewriter.create<mlir::scf::ForOp>(loc, zeroIdx, chunkLenIdx, oneIdx, mlir::ValueRange{});
            rewriter.atStartOf(entryLoop.getBody(), [&](SubOpRewriter& rewriter) {
               mlir::Value entryRef = rewriter.create<util::ArrayElementPtrOp>(loc, util::RefType::get(storageType), chunkTyped, entryLoop.getInductionVar());
               ColumnMapping mapping;
               mapping.define(scanOp.getRef(), entryRef);
               rewriter.replaceTupleStream(scanOp, mapping);
            });
         });
         return success();
      }
      rewriter.inGPUKernelBody([&](SubOpRewriter& rewriter) {
         rewriter.loadGPUStepContext(loc, typeConverter); // resolves kernel-local on-device
         // StealBatch's per-launch counter: this kernel launches via gpu.launch_func directly, so
         // the counter is a plain trailing kernel arg (same pattern as the merge kernel's).
         mlir::Value bufScanCounterArg = rewriter.getGPUKernelBody()->addArgument(rewriter.getLLVMPtrType(), loc);
         mlir::Value bufScanCounter = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, i8PtrTy, bufScanCounterArg).getResult(0);

         auto numChunksFn = deviceFns(rewriter).growingBufferNumChunks();
         auto chunkPtrFn = deviceFns(rewriter).growingBufferChunkPtr();
         auto chunkLenFn = deviceFns(rewriter).growingBufferChunkLen();
         auto roundedLenFn = deviceFns(rewriter).getRoundedBatchLength();

         mlir::Value bufI8 = rewriter.create<util::GenericMemrefCastOp>(loc, i8PtrTy, rewriter.getMapped(scanOp.getState()));
         mlir::Value numChunks = rewriter.create<mlir::func::CallOp>(loc, numChunksFn, mlir::ValueRange{bufI8}).getResult(0);

         // Each block steals chunks until none is left; its threads stride over the chunk's entries.
         buildStealBatchLoop(rewriter, loc, bufScanCounter, numChunks, [&](SubOpRewriter& rewriter, mlir::Value chunkIdx) {
            mlir::Value chunkPtr = rewriter.create<mlir::func::CallOp>(loc, chunkPtrFn, mlir::ValueRange{bufI8, chunkIdx}).getResult(0);
            mlir::Value chunkLen = rewriter.create<mlir::func::CallOp>(loc, chunkLenFn, mlir::ValueRange{bufI8, chunkIdx}).getResult(0);
            // Round the chunk length up to a multiple of blockDim so every lane runs the same number
            // of for-iterations (warp stays converged); a per-iteration scf.if gates the real work.
            // Warp-cooperative fragment inserts otherwise break / hang on a diverged warp.
            mlir::Value roundedLen = rewriter.create<mlir::func::CallOp>(loc, roundedLenFn, mlir::ValueRange{chunkLen}).getResult(0);
            mlir::Value chunkLenIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, rewriter.getIndexType(), chunkLen);
            mlir::Value roundedLenIdx = rewriter.create<mlir::arith::IndexCastOp>(loc, rewriter.getIndexType(), roundedLen);
            mlir::Value chunkTyped = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(storageType), chunkPtr);
            mlir::Value tid = rewriter.create<mlir::gpu::ThreadIdOp>(loc, mlir::gpu::Dimension::x);
            mlir::Value bdim = rewriter.create<mlir::gpu::BlockDimOp>(loc, mlir::gpu::Dimension::x);
            auto forOp = rewriter.create<mlir::scf::ForOp>(loc, tid, roundedLenIdx, bdim, mlir::ValueRange{});
            rewriter.atStartOf(forOp.getBody(), [&](SubOpRewriter& rewriter) {
               mlir::Value iv = forOp.getInductionVar();
               mlir::Value inRange = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, iv, chunkLenIdx);
               auto ifOp = rewriter.create<mlir::scf::IfOp>(loc, inRange, /*withElseRegion=*/false);
               rewriter.atStartOf(ifOp.thenBlock(), [&](SubOpRewriter& rewriter) {
                  mlir::Value entryRef = rewriter.create<util::ArrayElementPtrOp>(loc, util::RefType::get(storageType), chunkTyped, iv);
                  ColumnMapping mapping;
                  mapping.define(scanOp.getRef(), entryRef);
                  rewriter.replaceTupleStream(scanOp, mapping);
               });
            });
         });
      });
      rewriter.finalizeAndLaunchGPUKernel(loc, 0, [&](SubOpRewriter::GPUStepLaunch& launch) {
         // The launch's work-stealing counter for the kernel's StealBatch chunk loop (the trailing
         // kernel arg bufScanCounterArg above; null if the runtime keeps its own).
         mlir::Value bufScanCounterHost = rt::DeviceMemoryFuncs::getWorkStealingCounter(rewriter, loc)({})[0];
         mlir::Value bufScanCounterLLVMPtr = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, rewriter.getLLVMPtrType(), bufScanCounterHost).getResult(0);
         return std::vector<mlir::Value>{launch.contextPtr, bufScanCounterLLVMPtr};
      });
      mlir::Value context = rewriter.storeGPUStepContext(loc);
      mlir::Value stream = rt::DeviceMemoryFuncs::getThreadStream(rewriter, loc)({})[0];
      // Auto-sized grid and block, clamped to the device caps the kernel-local slot arrays are sized
      // for -- unless the step reduces into thread-local simple states (kGpuReduceScanBlockSize).
      bool threadLocalReduce = false;
      if (auto step = scanOp->getParentOfType<subop::ExecutionStepOp>()) {
         for (mlir::Value operand : step->getOperands()) {
            if (auto kernelLocal = mlir::dyn_cast<subop::KernelLocalType>(operand.getType())) {
               threadLocalReduce |= kernelLocal.getLocality() == subop::KernelLocalityLvl::thread && mlir::isa<subop::SimpleStateType>(kernelLocal.getWrapped());
            }
         }
      }
      const bool fixedGeometry = threadLocalReduce && kGpuReduceScanBlockSize > 0;
      mlir::Value grid = fixedGeometry ? rt::DeviceMemoryFuncs::getSMCount(rewriter, loc)({})[0] : rewriter.create<arith::ConstantIntOp>(loc, -1, 32).getResult();
      mlir::Value block = rewriter.create<arith::ConstantIntOp>(loc, fixedGeometry ? kGpuReduceScanBlockSize : -1, 32);
      rewriter.callGPUStepWrapper(loc, context, grid, block, stream);
      return success();
   }
};

void populateBufferPatternsCPU(PatternRegistrar& patterns) {
   patterns.add<CreateBufferLowering>();
   patterns.add<ScanRefsVectorLowering>();
   patterns.add<MaterializeVectorLowering>();
   patterns.add<CreateThreadLocalBufferLowering>();
   patterns.add<MergeThreadLocalBuffer>();
}
void populateBufferPatternsGPU(PatternRegistrar& patterns) {
   patterns.add<CreateBufferLowering>();
   patterns.add<ScanRefsVectorLoweringGPU>(); // device buffer scan (not the host rt::BufferIterator path)
   patterns.add<MaterializeVectorLowering>();
   patterns.add<MergeThreadLocalBuffer>();
}

} // namespace lingodb::compiler::subop_to_cf
