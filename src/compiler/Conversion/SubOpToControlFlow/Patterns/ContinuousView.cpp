// Continuous views and their references: create, scan, gather/scatter/reduce, begin/end/offset.
#include "../DeviceFunctions.h"
#include "../Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

class ScanRefsContinuousViewLowering : public SubOpConversionPattern<subop::ScanRefsOp> {
   public:
   using SubOpConversionPattern<subop::ScanRefsOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanRefsOp scanOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      if (!mlir::isa<subop::ContinuousViewType, subop::ArrayType>(scanOp.getState().getType())) return failure();
      ColumnMapping mapping;
      auto loc = scanOp->getLoc();
      auto bufferType = mlir::cast<util::BufferType>(adaptor.getState().getType());
      mlir::Value typeSize = rewriter.create<util::SizeOfOp>(scanOp->getLoc(), rewriter.getIndexType(), typeConverter->convertType(bufferType.getT()));
      if (rewriter.emitsDeviceCode()) {
         // In-kernel (window operator): the per-group view is scanned sequentially by the
         // group's owning thread -- a plain loop, no host iteration callback.
         auto start = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 0);
         auto end = rewriter.create<util::BufferGetLen>(loc, rewriter.getIndexType(), adaptor.getState());
         auto c1 = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 1);
         auto forOp = rewriter.create<mlir::scf::ForOp>(loc, start, end, c1, mlir::ValueRange{});
         rewriter.atStartOf(forOp.getBody(), [&](SubOpRewriter& rewriter) {
            auto pair = rewriter.create<util::PackOp>(loc, mlir::ValueRange{forOp.getInductionVar(), adaptor.getState()});
            mapping.define(scanOp.getRef(), pair);
            rewriter.replaceTupleStream(scanOp, mapping);
         });
         return mlir::success();
      }

      auto* ctxt = rewriter.getContext();
      ModuleOp parentModule = typeSize.getDefiningOp()->getParentOfType<ModuleOp>();
      mlir::func::FuncOp funcOp;
      static size_t funcIds;
      auto ptrType = util::RefType::get(ctxt, IntegerType::get(ctxt, 8));
      auto plainBufferType = util::BufferType::get(ctxt, mlir::IntegerType::get(ctxt, 8));
      rewriter.atStartOf(parentModule.getBody(), [&](SubOpRewriter& rewriter) {
         funcOp = rewriter.create<mlir::func::FuncOp>(parentModule.getLoc(), "scan_cv_func" + std::to_string(funcIds++), mlir::FunctionType::get(ctxt, TypeRange{plainBufferType, rewriter.getI64Type(), rewriter.getI64Type(), ptrType}, TypeRange()));
      });
      auto* funcBody = new Block;
      mlir::Value buffer = funcBody->addArgument(plainBufferType, loc);
      mlir::Value startPos = funcBody->addArgument(rewriter.getI64Type(), loc);
      mlir::Value endPos = funcBody->addArgument(rewriter.getI64Type(), loc);

      mlir::Value contextPtr = funcBody->addArgument(ptrType, loc);
      funcOp.getBody().push_back(funcBody);
      rewriter.atStartOf(funcBody, [&](SubOpRewriter& rewriter) {
         auto guard = rewriter.loadStepRequirements(contextPtr, typeConverter);
         auto castedBuffer = rewriter.create<util::BufferCastOp>(loc, bufferType, buffer);
         startPos = rewriter.create<mlir::arith::IndexCastOp>(loc, rewriter.getIndexType(), startPos);
         endPos = rewriter.create<mlir::arith::IndexCastOp>(loc, rewriter.getIndexType(), endPos);
         auto one = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 1);
         auto forOp = rewriter.create<mlir::scf::ForOp>(scanOp->getLoc(), startPos, endPos, one);
         mlir::Block* block = forOp.getBody();
         rewriter.atStartOf(block, [&](SubOpRewriter& rewriter) {
            auto pair = rewriter.create<util::PackOp>(loc, mlir::ValueRange{forOp.getInductionVar(), castedBuffer});
            mapping.define(scanOp.getRef(), pair);
            rewriter.replaceTupleStream(scanOp, mapping);
         });
         rewriter.create<mlir::func::ReturnOp>(loc);
      });
      Value functionPointer = rewriter.create<mlir::func::ConstantOp>(loc, funcOp.getFunctionType(), SymbolRefAttr::get(rewriter.getStringAttr(funcOp.getSymName())));
      Value parallelConst = rewriter.create<mlir::arith::ConstantIntOp>(loc, scanOp->hasAttr("parallel"), rewriter.getI1Type());
      rt::Buffer::iterate(rewriter, loc)({parallelConst, adaptor.getState(), typeSize, functionPointer, rewriter.storeStepRequirements()});
      return mlir::success();

      return success();
   }
};

class ContinuousRefGatherOpLowering : public SubOpTupleStreamConsumerConversionPattern<subop::GatherOp, 2> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::GatherOp, 2>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::GatherOp gatherOp) const override {
      auto continuousRefEntryType = mlir::dyn_cast_or_null<subop::ContinuousEntryRefType>(gatherOp.getRef().getColumn().type);
      if (!continuousRefEntryType) { return failure(); }
      return success();
   }

   void rewrite(subop::GatherOp gatherOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto continuousRefEntryType = mlir::cast<subop::ContinuousEntryRefType>(gatherOp.getRef().getColumn().type);
      llvm::SmallVector<mlir::Value> unPackedReference;
      rewriter.createOrFold<util::UnPackOp>(unPackedReference, gatherOp->getLoc(), mapping.resolve(gatherOp, gatherOp.getRef()));
      EntryStorageHelper storageHelper(gatherOp, continuousRefEntryType.getMembers(), continuousRefEntryType.hasLock(), typeConverter);
      auto ptrType = storageHelper.getRefType();
      auto baseRef = rewriter.create<util::BufferGetRef>(gatherOp->getLoc(), ptrType, unPackedReference[1]);
      auto elementRef = rewriter.create<util::ArrayElementPtrOp>(gatherOp->getLoc(), ptrType, baseRef, unPackedReference[0]);
      storageHelper.loadIntoColumns(gatherOp.getMapping(), mapping, elementRef, rewriter, gatherOp->getLoc());
      rewriter.replaceTupleStream(gatherOp, mapping);
   }
};

class ContinuousRefScatterOpLowering : public SubOpTupleStreamConsumerConversionPattern<subop::ScatterOp, 2> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::ScatterOp, 2>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::ScatterOp scatterOp) const override {
      auto continuousRefEntryType = mlir::dyn_cast_or_null<subop::ContinuousEntryRefType>(scatterOp.getRef().getColumn().type);
      if (!continuousRefEntryType) { return failure(); }
      return success();
   }

   void rewrite(subop::ScatterOp scatterOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto continuousRefEntryType = mlir::cast<subop::ContinuousEntryRefType>(scatterOp.getRef().getColumn().type);
      llvm::SmallVector<mlir::Value> unpackedReference;
      rewriter.createOrFold<util::UnPackOp>(unpackedReference, scatterOp->getLoc(), mapping.resolve(scatterOp, scatterOp.getRef()));
      EntryStorageHelper storageHelper(scatterOp, continuousRefEntryType.getMembers(), continuousRefEntryType.hasLock(), typeConverter);
      auto ptrType = storageHelper.getRefType();
      auto baseRef = rewriter.create<util::BufferGetRef>(scatterOp->getLoc(), ptrType, unpackedReference[1]);
      auto elementRef = rewriter.create<util::ArrayElementPtrOp>(scatterOp->getLoc(), ptrType, baseRef, unpackedReference[0]);
      auto values = storageHelper.getValueMap(elementRef, rewriter, scatterOp->getLoc());
      for (auto x : scatterOp.getMapping().getMapping()) {
         values.set(x.first, mapping.resolve(scatterOp, x.second));
      }
      values.store();
      rewriter.eraseOp(scatterOp);
   }
};

class ReduceContinuousRefLowering : public SubOpTupleStreamConsumerConversionPattern<subop::ReduceOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::ReduceOp>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::ReduceOp reduceOp) const override {
      auto continuousRefEntryType = mlir::dyn_cast_or_null<subop::ContinuousEntryRefType>(reduceOp.getRef().getColumn().type);
      if (!continuousRefEntryType) { return failure(); }
      if (reduceOp->hasAttr("atomic")) {
         return failure();
      }
      return success();
   }

   void rewrite(subop::ReduceOp reduceOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto continuousRefEntryType = mlir::cast<subop::ContinuousEntryRefType>(reduceOp.getRef().getColumn().type);
      llvm::SmallVector<mlir::Value> unpackedReference;
      rewriter.createOrFold<util::UnPackOp>(unpackedReference, reduceOp->getLoc(), mapping.resolve(reduceOp, reduceOp.getRef()));
      EntryStorageHelper storageHelper(reduceOp, continuousRefEntryType.getMembers(), continuousRefEntryType.hasLock(), typeConverter);
      auto ptrType = storageHelper.getRefType();
      auto baseRef = rewriter.create<util::BufferGetRef>(reduceOp->getLoc(), ptrType, unpackedReference[1]);
      auto elementRef = rewriter.create<util::ArrayElementPtrOp>(reduceOp->getLoc(), ptrType, baseRef, unpackedReference[0]);
      auto values = storageHelper.getValueMap(elementRef, rewriter, reduceOp->getLoc());
      llvm::SmallVector<mlir::Value> arguments;
      for (auto attr : reduceOp.getColumns()) {
         mlir::Value arg = mapping.resolve(reduceOp, mlir::cast<tuples::ColumnRefAttr>(attr));
         if (arg.getType() != mlir::cast<tuples::ColumnRefAttr>(attr).getColumn().type) {
            arg = rewriter.create<mlir::UnrealizedConversionCastOp>(reduceOp->getLoc(), mlir::cast<tuples::ColumnRefAttr>(attr).getColumn().type, arg).getResult(0);
         }
         arguments.push_back(arg);
      }
      for (auto member : reduceOp.getMembers()) {
         mlir::Value arg = values.get(mlir::cast<subop::MemberAttr>(member).getMember());
         if (arg.getType() != reduceOp.getRegion().getArgument(arguments.size()).getType()) {
            arg = rewriter.create<mlir::UnrealizedConversionCastOp>(reduceOp->getLoc(), reduceOp.getRegion().getArgument(arguments.size()).getType(), arg).getResult(0);
         }
         arguments.push_back(arg);
      }

      rewriter.inlineBlock<tuples::ReturnOpAdaptor>(&reduceOp.getRegion().front(), arguments, [&](tuples::ReturnOpAdaptor adaptor) {
         for (size_t i = 0; i < reduceOp.getMembers().size(); i++) {
            auto member = mlir::cast<subop::MemberAttr>(reduceOp.getMembers()[i]).getMember();
            auto& memberVal = values.get(member);
            auto updatedVal = adaptor.getResults()[i];
            if (updatedVal.getType() != memberVal.getType()) {
               updatedVal = rewriter.create<mlir::UnrealizedConversionCastOp>(reduceOp->getLoc(), memberVal.getType(), updatedVal).getResult(0);
            }
            memberVal = updatedVal;
         }
         values.store();
         rewriter.eraseOp(reduceOp);
      });
   }
};

class ReduceContinuousRefAtomicLowering : public SubOpTupleStreamConsumerConversionPattern<subop::ReduceOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::ReduceOp>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::ReduceOp reduceOp) const override {
      auto continuousRefEntryType = mlir::dyn_cast_or_null<subop::ContinuousEntryRefType>(reduceOp.getRef().getColumn().type);
      if (!continuousRefEntryType) { return failure(); }
      if (!reduceOp->hasAttr("atomic")) {
         return failure();
      }
      return success();
   }

   void rewrite(subop::ReduceOp reduceOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto continuousRefEntryType = mlir::cast<subop::ContinuousEntryRefType>(reduceOp.getRef().getColumn().type);
      auto loc = reduceOp->getLoc();
      llvm::SmallVector<mlir::Value> unpackedReference;
      rewriter.createOrFold<util::UnPackOp>(unpackedReference, reduceOp->getLoc(), mapping.resolve(reduceOp, reduceOp.getRef()));
      EntryStorageHelper storageHelper(reduceOp, continuousRefEntryType.getMembers(), continuousRefEntryType.hasLock(), typeConverter);
      auto ptrType = storageHelper.getRefType();
      auto baseRef = rewriter.create<util::BufferGetRef>(reduceOp->getLoc(), ptrType, unpackedReference[1]);
      auto elementRef = rewriter.create<util::ArrayElementPtrOp>(reduceOp->getLoc(), ptrType, baseRef, unpackedReference[0]);
      auto valueRef = storageHelper.getPointer(elementRef, mlir::cast<subop::MemberAttr>(reduceOp.getMembers()[0]).getMember(), rewriter, loc);
      implementAtomicReduce(reduceOp, rewriter, valueRef, mapping);
   }
};

class CreateContinuousViewLowering : public SubOpConversionPattern<subop::CreateContinuousView> {
   using SubOpConversionPattern<subop::CreateContinuousView>::SubOpConversionPattern;
   LogicalResult matchAndRewrite(subop::CreateContinuousView createOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      if (mlir::isa<subop::ArrayType>(createOp.getSource().getType())) {
         //todo: for now: every sorted view is equivalent to continuous view
         rewriter.replaceOp(createOp, adaptor.getSource());
         return success();
      }
      if (mlir::isa<subop::SortedViewType>(createOp.getSource().getType())) {
         //todo: for now: every sorted view is equivalent to continuous view
         rewriter.replaceOp(createOp, adaptor.getSource());
         return success();
      }
      auto bufferType = mlir::dyn_cast<subop::BufferType>(createOp.getSource().getType());
      if (!bufferType) return failure();
      if (rewriter.emitsDeviceCode()) {
         // In-kernel (window operator): flatten the per-group device GrowingBuffer into a
         // contiguous row array; the result already carries util.buffer's (ptr,len) encoding.
         // Declared with the generic buffer<i8> type (one query may flatten views of several
         // row types); cast to the concrete view type at the call site.
         auto flatFn = deviceFns(rewriter).GrowingBufferAsFlat();
         mlir::Value flat = rewriter.create<mlir::func::CallOp>(createOp->getLoc(), flatFn, mlir::ValueRange{adaptor.getSource()}).getResult(0);
         flat = rewriter.create<util::BufferCastOp>(createOp->getLoc(), typeConverter->convertType(createOp.getType()), flat);
         rewriter.replaceOp(createOp, flat);
         return success();
      }
      auto genericBuffer = rt::GrowingBuffer::asContinuous(rewriter, createOp->getLoc())({adaptor.getSource()})[0];
      rewriter.replaceOpWithNewOp<util::BufferCastOp>(createOp, typeConverter->convertType(createOp.getType()), genericBuffer);
      return success();
   }
};

class GetBeginLowering : public SubOpTupleStreamConsumerConversionPattern<subop::GetBeginReferenceOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::GetBeginReferenceOp>::SubOpTupleStreamConsumerConversionPattern;
   LogicalResult match(subop::GetBeginReferenceOp getBeginReferenceOp) const override {
      return success();
   }

   void rewrite(subop::GetBeginReferenceOp getBeginReferenceOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto zero = rewriter.create<mlir::arith::ConstantIndexOp>(getBeginReferenceOp->getLoc(), 0);
      auto packed = rewriter.create<util::PackOp>(getBeginReferenceOp->getLoc(), mlir::ValueRange{zero, adaptor.getState()});
      mapping.define(getBeginReferenceOp.getRef(), packed);
      rewriter.replaceTupleStream(getBeginReferenceOp, mapping);
   }
};

class GetEndLowering : public SubOpTupleStreamConsumerConversionPattern<subop::GetEndReferenceOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::GetEndReferenceOp>::SubOpTupleStreamConsumerConversionPattern;
   LogicalResult match(subop::GetEndReferenceOp getEndReferenceOp) const override {
      return success();
   }

   void rewrite(subop::GetEndReferenceOp getEndReferenceOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto len = rewriter.create<util::BufferGetLen>(getEndReferenceOp->getLoc(), rewriter.getIndexType(), adaptor.getState());
      auto one = rewriter.create<mlir::arith::ConstantIndexOp>(getEndReferenceOp->getLoc(), 1);
      auto lastOffset = rewriter.create<mlir::arith::SubIOp>(getEndReferenceOp->getLoc(), len, one);
      auto packed = rewriter.create<util::PackOp>(getEndReferenceOp->getLoc(), mlir::ValueRange{lastOffset, adaptor.getState()});
      mapping.define(getEndReferenceOp.getRef(), packed);
      rewriter.replaceTupleStream(getEndReferenceOp, mapping);
   }
};

class EntriesBetweenLowering : public SubOpTupleStreamConsumerConversionPattern<subop::EntriesBetweenOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::EntriesBetweenOp>::SubOpTupleStreamConsumerConversionPattern;
   LogicalResult match(subop::EntriesBetweenOp op) const override {
      return success();
   }

   void rewrite(subop::EntriesBetweenOp op, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      llvm::SmallVector<mlir::Value> unpackedLeft;
      llvm::SmallVector<mlir::Value> unpackedRight;
      rewriter.createOrFold<util::UnPackOp>(unpackedLeft, op->getLoc(), mapping.resolve(op, op.getLeftRef()));
      rewriter.createOrFold<util::UnPackOp>(unpackedRight, op->getLoc(), mapping.resolve(op, op.getRightRef()));
      mlir::Value difference = rewriter.create<mlir::arith::SubIOp>(op->getLoc(), unpackedRight[0], unpackedLeft[0]);
      if (!op.getBetween().getColumn().type.isIndex()) {
         difference = rewriter.create<mlir::arith::IndexCastOp>(op->getLoc(), op.getBetween().getColumn().type, difference);
      }
      mapping.define(op.getBetween(), difference);
      rewriter.replaceTupleStream(op, mapping);
   }
};

class OffsetReferenceByLowering : public SubOpTupleStreamConsumerConversionPattern<subop::OffsetReferenceBy> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::OffsetReferenceBy>::SubOpTupleStreamConsumerConversionPattern;
   LogicalResult match(subop::OffsetReferenceBy op) const override {
      return success();
   }

   void rewrite(subop::OffsetReferenceBy op, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      llvm::SmallVector<mlir::Value> unpackedRef;
      rewriter.createOrFold<util::UnPackOp>(unpackedRef, op->getLoc(), mapping.resolve(op, op.getRef()));
      auto offset = mapping.resolve(op, op.getIdx());
      if (!offset.getType().isIndex()) {
         offset = rewriter.create<mlir::arith::IndexCastOp>(op->getLoc(), rewriter.getIndexType(), offset);
      }
      offset = rewriter.create<mlir::arith::IndexCastOp>(op->getLoc(), rewriter.getI64Type(), offset);
      auto currIdx = rewriter.create<mlir::arith::IndexCastOp>(op->getLoc(), rewriter.getI64Type(), unpackedRef[0]);
      mlir::Value newIdx = rewriter.create<mlir::arith::AddIOp>(op->getLoc(), currIdx, offset);
      newIdx = rewriter.create<mlir::arith::MaxSIOp>(op->getLoc(), rewriter.create<mlir::arith::ConstantIntOp>(op->getLoc(), 0, rewriter.getI64Type()), newIdx);
      newIdx = rewriter.create<mlir::arith::IndexCastOp>(op->getLoc(), rewriter.getIndexType(), newIdx);
      auto length = rewriter.create<util::BufferGetLen>(op->getLoc(), rewriter.getIndexType(), unpackedRef[1]);
      auto maxIdx = rewriter.create<mlir::arith::SubIOp>(op->getLoc(), length, rewriter.create<mlir::arith::ConstantIndexOp>(op->getLoc(), 1));
      newIdx = rewriter.create<mlir::arith::MinUIOp>(op->getLoc(), maxIdx, newIdx);

      auto newRef = rewriter.create<util::PackOp>(op->getLoc(), mlir::ValueRange{newIdx, unpackedRef[1]});
      mapping.define(op.getNewRef(), newRef);
      rewriter.replaceTupleStream(op, mapping);
   }
};

// Top-level GPU scan of a continuous view (window operator WITHOUT partition-by: the whole
// stream is one partition, materialized+sorted at step level). Mirrors the single-warp
// sorted-view scan -- one warp strides the device-resident flat buffer in lane order, which
// the rank-ordered appenders turn into the correct global order -- but defines the
// CONTINUOUS-VIEW pair ref (index, buffer) that the frame/rank arithmetic
// (GetBegin/GetEnd/EntriesBetween/OffsetReferenceBy/ContinuousRefGather) consumes.
class ScanRefsContinuousViewLoweringGPU : public SubOpConversionPattern<subop::ScanRefsOp> {
   public:
   using SubOpConversionPattern<subop::ScanRefsOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanRefsOp scanOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      if (!mlir::isa<subop::ContinuousViewType>(scanOp.getState().getType())) return failure();
      // Nested (per-group) view scans run inside an existing kernel and are handled by the
      // in-kernel branch of ScanRefsContinuousViewLowering; this pattern builds the kernel
      // for a step DRIVEN by the view scan.
      if (rewriter.emitsDeviceCode() || rewriter.isKernelFinalized()) return failure();
      auto loc = scanOp->getLoc();

      rewriter.inGPUKernelBody([&](SubOpRewriter& rewriter) {
         rewriter.loadGPUStepContext(loc, typeConverter);
         mlir::Value buffer = rewriter.getMapped(scanOp.getState());
         // Single-warp strided iteration (lane l handles rows l, l+32, ...): the appenders are
         // warp-cooperative and rank-ordered, so one warp preserves the sorted order. More than
         // one warp would permute the result through the global slot lock.
         mlir::Value start = rewriter.create<mlir::gpu::ThreadIdOp>(loc, mlir::gpu::Dimension::x);
         mlir::Value stride = rewriter.create<mlir::gpu::BlockDimOp>(loc, mlir::gpu::Dimension::x);
         auto end = rewriter.create<util::BufferGetLen>(loc, rewriter.getIndexType(), buffer);
         auto forOp = rewriter.create<mlir::scf::ForOp>(loc, start, end, stride, mlir::ValueRange{});
         rewriter.atStartOf(forOp.getBody(), [&](SubOpRewriter& rewriter) {
            auto pair = rewriter.create<util::PackOp>(loc, mlir::ValueRange{forOp.getInductionVar(), buffer});
            ColumnMapping mapping;
            mapping.define(scanOp.getRef(), pair);
            rewriter.replaceTupleStream(scanOp, mapping);
         });
      });

      // [Wrapper zone] one-warp kernel launch + sync (same shape as the sorted-view scan)
      mlir::gpu::GPUFuncOp kernel = rewriter.finalizeGPUKernel();
      auto wrapper = rewriter.getGPUStepWrapper();
      rewriter.atGPUStepLaunch(loc, [&](SubOpRewriter::GPUStepLaunch& launch) {
         std::vector<mlir::Value> kernelArgs = launch.kernelArgs;
         kernelArgs.push_back(launch.contextPtr);
         const auto blk = mlir::gpu::KernelDim3{.x = launch.blockDimX, .y = launch.one, .z = launch.one};
         const auto grd = mlir::gpu::KernelDim3{.x = launch.gridDimX, .y = launch.one, .z = launch.one};
         rewriter.launchGPUKernelAndWait(loc, kernel, rewriter.getGPUKernelFunc().getName(), grd, blk, 0, kernelArgs, launch.stream);
      });

      // [Main zone] pack the view into the GPU step context and call the wrapper (1 block x 1 warp)
      mlir::Value gpuContextPtr = rewriter.storeStepRequirementsGPU();
      mlir::Value gpuContextI8 = rewriter.create<util::GenericMemrefCastOp>(loc, rewriter.getI8PtrType(), gpuContextPtr);
      mlir::Value streamI8 = rt::DeviceMemoryFuncs::getThreadStream(rewriter, loc)({})[0];
      mlir::Value gridOne = rewriter.create<arith::ConstantIntOp>(loc, 1, 32);
      mlir::Value blockWarp = rewriter.create<arith::ConstantIntOp>(loc, 32, 32);
      mlir::Value nullBatch = rewriter.create<util::InvalidRefOp>(loc, rewriter.getI8PtrType());
      mlir::Value zeroI32 = rewriter.create<arith::ConstantIntOp>(loc, 0, 32);
      rewriter.create<mlir::func::CallOp>(loc, wrapper, mlir::ValueRange{nullBatch, zeroI32, gpuContextI8, gridOne, blockWarp, streamI8});
      return success();
   }
};

void populateContinuousViewPatternsCPU(PatternRegistrar& patterns) {
   patterns.add<CreateContinuousViewLowering>();
   patterns.add<ScanRefsContinuousViewLowering>();
   patterns.add<ContinuousRefGatherOpLowering>();
   patterns.add<ContinuousRefScatterOpLowering>();
   patterns.add<ReduceContinuousRefLowering>();
   patterns.add<ReduceContinuousRefAtomicLowering>();
   patterns.add<OffsetReferenceByLowering>();
   patterns.add<GetBeginLowering>();
   patterns.add<GetEndLowering>();
   patterns.add<EntriesBetweenLowering>();
}
void populateContinuousViewPatternsGPU(PatternRegistrar& patterns) {
   patterns.add<CreateContinuousViewLowering>();
   patterns.add<ScanRefsContinuousViewLoweringGPU>(); // top-level (kernel-building); must precede the host/in-kernel pattern
   patterns.add<ScanRefsContinuousViewLowering>();
   patterns.add<ContinuousRefGatherOpLowering>();
   patterns.add<ContinuousRefScatterOpLowering>();
   patterns.add<ReduceContinuousRefLowering>();
   patterns.add<ReduceContinuousRefAtomicLowering>();
   patterns.add<OffsetReferenceByLowering>();
   patterns.add<GetBeginLowering>();
   patterns.add<GetEndLowering>();
   patterns.add<EntriesBetweenLowering>();
}

} // namespace lingodb::compiler::subop_to_cf
