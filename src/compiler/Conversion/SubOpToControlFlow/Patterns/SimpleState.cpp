// Simple states (single-row aggregation state): create, scan, lookup, merge.
#include "../Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

class MergeThreadLocalSimpleState : public SubOpConversionPattern<subop::MergeOp> {
   public:
   using SubOpConversionPattern<subop::MergeOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::MergeOp mergeOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      if (!mlir::isa<subop::SimpleStateType>(mergeOp.getType())) return mlir::failure();
      auto ptrType = util::RefType::get(getContext(), IntegerType::get(getContext(), 8));
      auto loc = mergeOp->getLoc();
      mlir::func::FuncOp combineFn;
      static size_t id = 0;
      ModuleOp parentModule = mergeOp->getParentOfType<ModuleOp>();
      auto simpleStateType = mlir::cast<subop::SimpleStateType>(mergeOp.getType());
      EntryStorageHelper storageHelper(mergeOp, simpleStateType.getMembers(), simpleStateType.hasLock(), typeConverter);

      rewriter.atStartOf(parentModule.getBody(), [&](SubOpRewriter& rewriter) {
         combineFn = rewriter.create<mlir::func::FuncOp>(parentModule.getLoc(), "simple_state__combine_fn" + std::to_string(id++), mlir::FunctionType::get(getContext(), TypeRange({ptrType, ptrType}), TypeRange()));
      });
      {
         auto* funcBody = new Block;
         Value left = funcBody->addArgument(ptrType, loc);
         Value dest = left;
         Value right = funcBody->addArgument(ptrType, loc);
         combineFn.getBody().push_back(funcBody);
         rewriter.atStartOf(funcBody, [&](SubOpRewriter& rewriter) {
            auto leftValues = storageHelper.getValueMap(left, rewriter, loc);
            auto rightValues = storageHelper.getValueMap(right, rewriter, loc);
            llvm::SmallVector<mlir::Value> args;
            args.insert(args.end(), leftValues.begin(), leftValues.end());
            args.insert(args.end(), rightValues.begin(), rightValues.end());
            for (size_t i = 0; i < args.size(); i++) {
               auto expectedType = mergeOp.getCombineFn().front().getArgument(i).getType();
               if (args[i].getType() != expectedType) {
                  args[i] = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, expectedType, args[i]).getResult(0);
               }
            }
            Block* sortLambda = &mergeOp.getCombineFn().front();
            rewriter.inlineBlock<tuples::ReturnOpAdaptor>(sortLambda, args, [&](tuples::ReturnOpAdaptor adaptor) {
               storageHelper.storeOrderedValues(dest, adaptor.getResults(), rewriter, loc);
            });
            rewriter.create<mlir::func::ReturnOp>(loc);
         });
      }

      Value combineFnPtr = rewriter.create<mlir::func::ConstantOp>(loc, combineFn.getFunctionType(), SymbolRefAttr::get(rewriter.getStringAttr(combineFn.getSymName())));
      mlir::Value merged = rt::SimpleState::merge(rewriter, mergeOp->getLoc())(mlir::ValueRange{adaptor.getThreadLocal(), combineFnPtr})[0];
      merged = rewriter.create<util::GenericMemrefCastOp>(mergeOp->getLoc(), typeConverter->convertType(mergeOp.getType()), merged);
      rewriter.replaceOp(mergeOp, merged);
      return mlir::success();
   }
};

class ScanRefsSimpleStateLowering : public SubOpConversionPattern<subop::ScanRefsOp> {
   public:
   using SubOpConversionPattern<subop::ScanRefsOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanRefsOp scanOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      if (!mlir::isa<subop::SimpleStateType>(scanOp.getState().getType())) return failure();
      ColumnMapping mapping;
      mapping.define(scanOp.getRef(), adaptor.getState());
      rewriter.replaceTupleStream(scanOp, mapping);
      return success();
   }
};

class LookupSimpleStateLowering : public SubOpTupleStreamConsumerConversionPattern<subop::LookupOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::LookupOp>::SubOpTupleStreamConsumerConversionPattern;
   LogicalResult match(subop::LookupOp lookupOp) const override {
      auto stateType = lookupOp.getState().getType();
      if (mlir::isa<subop::KernelLocalType>(stateType)) {
         stateType = mlir::cast<subop::KernelLocalType>(stateType).getWrapped();
      }
      if (!mlir::isa<subop::SimpleStateType>(stateType)) return failure();
      return success();
   }

   void rewrite(subop::LookupOp lookupOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      mapping.define(lookupOp.getRef(), adaptor.getState());
      rewriter.replaceTupleStream(lookupOp, mapping);
   }
};

class CreateSimpleStateLowering : public SubOpConversionPattern<subop::CreateSimpleStateOp> {
   public:
   using SubOpConversionPattern<subop::CreateSimpleStateOp>::SubOpConversionPattern;
   LogicalResult matchAndRewrite(subop::CreateSimpleStateOp createOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto simpleStateType = mlir::dyn_cast_or_null<subop::SimpleStateType>(createOp.getType());
      if (!simpleStateType) return failure();

      mlir::Value ref;
      if (createOp->hasAttr("allocateOnHeap")) {
         auto loweredType = mlir::cast<util::RefType>(typeConverter->convertType(createOp.getType()));
         mlir::Value typeSize = rewriter.create<util::SizeOfOp>(createOp->getLoc(), rewriter.getIndexType(), loweredType.getElementType());
         ref = rt::SimpleState::create(rewriter, createOp->getLoc())(mlir::ValueRange{typeSize})[0];
         ref = rewriter.create<util::GenericMemrefCastOp>(createOp->getLoc(), loweredType, ref);

      } else {
         rewriter.atStartOf(&createOp->getParentOfType<mlir::func::FuncOp>().getFunctionBody().front(), [&](SubOpRewriter& rewriter) {
            ref = rewriter.create<util::AllocaOp>(createOp->getLoc(), typeConverter->convertType(createOp.getType()), mlir::Value());
         });
      }
      if (!createOp.getInitFn().empty()) {
         EntryStorageHelper storageHelper(createOp, simpleStateType.getMembers(), simpleStateType.hasLock(), typeConverter);
         rewriter.inlineBlock<tuples::ReturnOpAdaptor>(&createOp.getInitFn().front(), {}, [&](tuples::ReturnOpAdaptor returnOpAdaptor) {
            storageHelper.storeOrderedValues(ref, returnOpAdaptor.getResults(), rewriter, createOp->getLoc());
         });
      }
      rewriter.replaceOp(createOp, ref);
      return mlir::success();
   }
};

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//////       GPU Patterns                                                                                                      //
/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
class CreateSimpleStateLoweringGPU : public SubOpConversionPattern<subop::CreateSimpleStateOp> {
   public:
   using SubOpConversionPattern<subop::CreateSimpleStateOp>::SubOpConversionPattern;
   LogicalResult matchAndRewrite(subop::CreateSimpleStateOp createOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto simpleStateType = mlir::dyn_cast_or_null<subop::SimpleStateType>(createOp.getType());
      if (!simpleStateType) return failure();

      mlir::Value ref;
      if (createOp->hasAttr("allocateOnHeap")) {
         auto loweredType = mlir::cast<util::RefType>(typeConverter->convertType(createOp.getType()));
         mlir::Value typeSize = rewriter.create<util::SizeOfOp>(createOp->getLoc(), rewriter.getIndexType(), loweredType.getElementType());
         ref = rt::SimpleState::create(rewriter, createOp->getLoc())(mlir::ValueRange{typeSize})[0];
         ref = rewriter.create<util::GenericMemrefCastOp>(createOp->getLoc(), loweredType, ref);

      } else {
         // The enclosing "function" is a func::FuncOp on the CPU/wrapper path but a
         // gpu::GPUFuncOp when this CreateSimpleState is lowered inside a GPU kernel (e.g. a
         // scalar/constant subquery in a nested_map -- q16/q20). Use FunctionOpInterface so we
         // find either; getParentOfType<func::FuncOp> returned null on GPU -> segfault.
         auto funcOp = createOp->getParentOfType<mlir::FunctionOpInterface>();
         rewriter.atStartOf(&funcOp.getFunctionBody().front(), [&](SubOpRewriter& rewriter) {
            ref = rewriter.create<util::AllocaOp>(createOp->getLoc(), typeConverter->convertType(createOp.getType()), mlir::Value());
         });
      }
      if (!createOp.getInitFn().empty()) {
         EntryStorageHelper storageHelper(createOp, simpleStateType.getMembers(), false, typeConverter);
         rewriter.inlineBlock<tuples::ReturnOpAdaptor>(&createOp.getInitFn().front(), {}, [&](tuples::ReturnOpAdaptor returnOpAdaptor) {
            storageHelper.storeOrderedValues(ref, returnOpAdaptor.getResults(), rewriter, createOp->getLoc());
         });
      }
      rewriter.replaceOp(createOp, ref);
      return mlir::success();
   }
};

class ScanRefsSimpleStateLoweringGPU : public SubOpConversionPattern<subop::ScanRefsOp> {
   public:
   using SubOpConversionPattern<subop::ScanRefsOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanRefsOp scanOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      if (!mlir::isa<subop::SimpleStateType>(scanOp.getState().getType())) return failure();
      // Nested scan (this step's kernel is already built, e.g. scanning an EXISTS-marker
      // simple_state inside a nested execution step): inline it into the current kernel instead
      // of building a second kernel. A SimpleState has a single entry, so the ref IS the state;
      // building another kernel here would corrupt the first (finalizeGPUKernel moves the shared
      // kernelBlock). This is what unblocks the EXISTS/anti-join queries (TPC-H q11/q16/q20/q22).
      if (rewriter.isKernelFinalized()) {
         ColumnMapping mapping;
         mapping.define(scanOp.getRef(), rewriter.getMapped(scanOp.getState()));
         rewriter.replaceTupleStream(scanOp, mapping);
         return success();
      }
      auto loc = scanOp->getLoc();
      rewriter.inGPUKernelBody([&](SubOpRewriter& rewriter) {
         rewriter.loadGPUStepContext(loc, typeConverter);

         ColumnMapping mapping;
         mapping.define(scanOp.getRef(), rewriter.getMapped(scanOp.getState()));
         rewriter.replaceTupleStream(scanOp, mapping);
      });
      rewriter.finalizeAndLaunchGPUKernel(loc);
      mlir::Value context = rewriter.storeGPUStepContext(loc);
      mlir::Value stream = rt::DeviceMemoryFuncs::getThreadStream(rewriter, loc)({})[0];
      // One thread: a SimpleState has a single entry.
      mlir::Value gridOne = rewriter.create<arith::ConstantIntOp>(loc, 1, 32);
      mlir::Value blockOne = rewriter.create<arith::ConstantIntOp>(loc, 1, 32);
      rewriter.callGPUStepWrapper(loc, context, gridOne, blockOne, stream);
      return success();
   }
};

void populateSimpleStatePatternsCPU(PatternRegistrar& patterns) {
   patterns.add<CreateSimpleStateLowering>();
   patterns.add<ScanRefsSimpleStateLowering>();
   patterns.add<LookupSimpleStateLowering>();
   patterns.add<MergeThreadLocalSimpleState>();
}
void populateSimpleStatePatternsGPU(PatternRegistrar& patterns) {
   patterns.add<CreateSimpleStateLoweringGPU>();
   patterns.add<ScanRefsSimpleStateLoweringGPU>();
   patterns.add<LookupSimpleStateLowering>();
   patterns.add<MergeThreadLocalSimpleState>();
}

} // namespace lingodb::compiler::subop_to_cf
