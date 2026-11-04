// Hash-indexed views, segment-tree views (window frames) and arrays.
#include "../DeviceFunctions.h"
#include "../Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

class CreateArrayLowering : public SubOpConversionPattern<subop::CreateArrayOp> {
   public:
   using SubOpConversionPattern<subop::CreateArrayOp>::SubOpConversionPattern;
   LogicalResult matchAndRewrite(subop::CreateArrayOp createOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto arrayType = createOp.getType();
      auto loc = createOp->getLoc();
      EntryStorageHelper storageHelper(createOp, arrayType.getMembers(), arrayType.hasLock(), typeConverter);

      Value tpl = rewriter.create<util::LoadOp>(loc, adaptor.getNumElements());
      Value numElements = rewriter.create<util::UnPackOp>(loc, tpl).getResults()[0];
      auto elementType = storageHelper.getStorageType();
      auto typeSize = rewriter.create<util::SizeOfOp>(loc, rewriter.getIndexType(), elementType);
      auto numBytes = rewriter.create<mlir::arith::MulIOp>(loc, typeSize, numElements);
      mlir::Value vector = rt::Buffer::createZeroed(rewriter, loc)({numBytes})[0];
      rewriter.replaceOpWithNewOp<util::BufferCastOp>(createOp, typeConverter->convertType(createOp.getType()), vector);
      return mlir::success();
   }
};

class CreateSegmentTreeViewLowering : public SubOpConversionPattern<subop::CreateSegmentTreeView> {
   public:
   using SubOpConversionPattern<subop::CreateSegmentTreeView>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::CreateSegmentTreeView createOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      static size_t id = 0;
      auto loc = createOp->getLoc();
      auto continuousType = createOp.getSource().getType();

      auto ptrType = util::RefType::get(getContext(), IntegerType::get(getContext(), 8));

      ModuleOp parentModule = createOp->getParentOfType<ModuleOp>();
      EntryStorageHelper sourceStorageHelper(createOp, continuousType.getMembers(), continuousType.hasLock(), typeConverter);
      EntryStorageHelper viewStorageHelper(createOp, createOp.getType().getValueMembers(), continuousType.hasLock(), typeConverter);
      mlir::TupleType sourceElementType = sourceStorageHelper.getStorageType();
      mlir::TupleType viewElementType = viewStorageHelper.getStorageType();

      mlir::func::FuncOp initialFn;
      mlir::func::FuncOp combineFn;
      // On the GPU (window frames inside the read-out kernel) the init/combine functions become
      // device functions and the "view" is just the flat row array -- the lookup evaluates the
      // frame directly (SegmentTreeNaiveLookup), so no tree is built at all.
      const bool inKernel = rewriter.emitsDeviceCode();
      if (inKernel) {
         rewriter.atStartOf(rewriter.getGPUModule().getBody(), [&](SubOpRewriter& rewriter) {
            auto* ctxt = rewriter.getContext();
            initialFn = rewriter.create<mlir::func::FuncOp>(parentModule.getLoc(), "segment_tree_initial_fn" + std::to_string(id++), mlir::FunctionType::get(getContext(), TypeRange({ptrType, ptrType}), TypeRange()));
            combineFn = rewriter.create<mlir::func::FuncOp>(parentModule.getLoc(), "segment_tree_combine_fn" + std::to_string(id++), mlir::FunctionType::get(getContext(), TypeRange({ptrType, ptrType, ptrType}), TypeRange()));
            // Indirect-called through SegmentTreeNaiveLookup; keep them out of the kernel.
            auto noinline = mlir::ArrayAttr::get(ctxt, {mlir::StringAttr::get(ctxt, "noinline")});
            initialFn->setAttr("passthrough", noinline);
            combineFn->setAttr("passthrough", noinline);
         });
      } else {
         rewriter.atStartOf(parentModule.getBody(), [&](SubOpRewriter& rewriter) {
            initialFn = rewriter.create<mlir::func::FuncOp>(parentModule.getLoc(), "segment_tree_initial_fn" + std::to_string(id++), mlir::FunctionType::get(getContext(), TypeRange({ptrType, ptrType}), TypeRange()));
            combineFn = rewriter.create<mlir::func::FuncOp>(parentModule.getLoc(), "segment_tree_combine_fn" + std::to_string(id++), mlir::FunctionType::get(getContext(), TypeRange({ptrType, ptrType, ptrType}), TypeRange()));
         });
      }
      {
         auto* funcBody = new Block;
         funcBody->addArguments(TypeRange({ptrType, ptrType}), {parentModule->getLoc(), parentModule->getLoc()});
         initialFn.getBody().push_back(funcBody);
         rewriter.atStartOf(funcBody, [&](SubOpRewriter& rewriter) {
            Value dest = funcBody->getArgument(0);
            Value src = funcBody->getArgument(1);
            auto sourceValues = sourceStorageHelper.getValueMap(src, rewriter, loc);
            llvm::SmallVector<mlir::Value> args;
            for (auto relevantMember : createOp.getRelevantMembers()) {
               args.push_back(sourceValues.get(mlir::cast<subop::MemberAttr>(relevantMember).getMember()));
            }
            Block* sortLambda = &createOp.getInitialFn().front();
            rewriter.inlineBlock<tuples::ReturnOpAdaptor>(sortLambda, args, [&](tuples::ReturnOpAdaptor adaptor) {
               viewStorageHelper.storeOrderedValues(dest, adaptor.getResults(), rewriter, loc);
            });
            rewriter.create<mlir::func::ReturnOp>(loc);
         });
      }
      {
         auto* funcBody = new Block;
         Value dest = funcBody->addArgument(ptrType, loc);
         Value left = funcBody->addArgument(ptrType, loc);
         Value right = funcBody->addArgument(ptrType, loc);
         combineFn.getBody().push_back(funcBody);
         rewriter.atStartOf(funcBody, [&](SubOpRewriter& rewriter) {
            auto leftValues = viewStorageHelper.getValueMap(left, rewriter, loc);
            auto rightValues = viewStorageHelper.getValueMap(right, rewriter, loc);
            llvm::SmallVector<mlir::Value> args;
            args.insert(args.end(), leftValues.begin(), leftValues.end());
            args.insert(args.end(), rightValues.begin(), rightValues.end());
            Block* sortLambda = &createOp.getCombineFn().front();
            rewriter.inlineBlock<tuples::ReturnOpAdaptor>(sortLambda, args, [&](tuples::ReturnOpAdaptor adaptor) {
               viewStorageHelper.storeOrderedValues(dest, adaptor.getResults(), rewriter, loc);
            });
            rewriter.create<mlir::func::ReturnOp>(loc);
         });
      }

      if (inKernel) {
         rewriter.inKernelSegmentTrees[adaptor.getSource()] = SubOpRewriter::InKernelSegmentTree{initialFn, combineFn, sourceElementType, viewElementType};
         rewriter.replaceOp(createOp, adaptor.getSource());
         return mlir::success();
      }
      Value initialFnPtr = rewriter.create<mlir::func::ConstantOp>(loc, initialFn.getFunctionType(), SymbolRefAttr::get(rewriter.getStringAttr(initialFn.getSymName())));
      Value combineFnPtr = rewriter.create<mlir::func::ConstantOp>(loc, combineFn.getFunctionType(), SymbolRefAttr::get(rewriter.getStringAttr(combineFn.getSymName())));
      //auto genericBuffer = rt::GrowingBuffer::sort(rewriter, loc)({adaptor.getToSort(), functionPointer})[0];
      Value sourceEntryTypeSize = rewriter.create<util::SizeOfOp>(loc, rewriter.getIndexType(), sourceElementType);
      Value stateTypeSize = rewriter.create<util::SizeOfOp>(loc, rewriter.getIndexType(), viewElementType);
      mlir::Value res = rt::SegmentTreeView::build(rewriter, loc)({adaptor.getSource(), sourceEntryTypeSize, initialFnPtr, combineFnPtr, stateTypeSize})[0];
      rewriter.replaceOp(createOp, res);
      return mlir::success();
   }
};

class ScanListLowering : public SubOpConversionPattern<subop::ScanListOp> {
   public:
   using SubOpConversionPattern<subop::ScanListOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanListOp scanOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto listType = mlir::dyn_cast_or_null<subop::ListType>(scanOp.getList().getType());
      if (!listType) return mlir::failure();
      auto lookupRefType = mlir::dyn_cast_or_null<subop::LookupEntryRefType>(listType.getT());
      if (!lookupRefType) return mlir::failure();
      auto hashIndexedViewType = mlir::dyn_cast_or_null<subop::HashIndexedViewType>(lookupRefType.getState());
      if (!hashIndexedViewType) return mlir::failure();
      ColumnMapping mapping;
      auto loc = scanOp->getLoc();
      llvm::SmallVector<mlir::Value> unpacked;
      rewriter.createOrFold<util::UnPackOp>(unpacked, loc, adaptor.getList());
      auto ptr = unpacked[0];
      auto hash = unpacked[1];
      auto initialValid = unpacked[2];
      auto iteratorType = ptr.getType();
      auto referenceType = mlir::cast<subop::ListType>(scanOp.getList().getType()).getT();
      rewriter.create<mlir::scf::IfOp>(
         loc, initialValid, [&](mlir::OpBuilder& builder1, mlir::Location loc) {
            auto whileOp = rewriter.create<mlir::scf::WhileOp>(loc, iteratorType, ptr);
            Block* before = new Block;
            Block* after = new Block;
            whileOp.getBefore().push_back(before);
            whileOp.getAfter().push_back(after);
            rewriter.create<scf::YieldOp>(loc);
            mlir::Value beforePtr = before->addArgument(iteratorType, loc);
            mlir::Value afterPtr = after->addArgument(iteratorType, loc);
            rewriter.atStartOf(before, [&](SubOpRewriter& rewriter) {
               auto tupleType = mlir::TupleType::get(getContext(), unpackTypes(referenceType.getMembers()));
               auto i8PtrType = rewriter.getPtrType();
               Value castedPtr = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(getContext(), mlir::TupleType::get(getContext(), {i8PtrType, rewriter.getIndexType(), tupleType})), beforePtr);
               Value valuePtr = rewriter.create<util::TupleElementPtrOp>(loc, util::RefType::get(getContext(), tupleType), castedPtr, 2);
               if (hashIndexedViewType.getCompareHashForLookup()) {
                  mlir::Value currHash = rewriter.create<util::LoadElementOp>(loc, rewriter.getIndexType(), castedPtr, 1);
                  mlir::Value hashEq = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, currHash, hash);
                  rewriter.create<mlir::scf::IfOp>(
                     loc, hashEq, [&](mlir::OpBuilder& builder1, mlir::Location loc) {
                        mapping.define(scanOp.getElem(), valuePtr);
                        rewriter.replaceTupleStream(scanOp, mapping);
                        builder1.create<mlir::scf::YieldOp>(loc);
                     });
               } else {
                  mapping.define(scanOp.getElem(), valuePtr);
                  rewriter.replaceTupleStream(scanOp, mapping);
               }
               mlir::Value next = rewriter.create<util::LoadElementOp>(loc, i8PtrType, castedPtr, 0);
               mlir::Value cond = rewriter.create<util::IsRefValidOp>(loc, rewriter.getI1Type(), next);
               rewriter.create<mlir::scf::ConditionOp>(loc, cond, next);
            });
            rewriter.atStartOf(after, [&](SubOpRewriter& rewriter) {
               rewriter.create<mlir::scf::YieldOp>(loc, afterPtr);
            });
         });

      return success();
   }
};

class LookupHashIndexedViewLowering : public SubOpTupleStreamConsumerConversionPattern<subop::LookupOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::LookupOp>::SubOpTupleStreamConsumerConversionPattern;
   LogicalResult match(subop::LookupOp lookupOp) const override {
      if (!mlir::isa<subop::HashIndexedViewType>(lookupOp.getState().getType())) return failure();
      return success();
   }

   void rewrite(subop::LookupOp lookupOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto loc = lookupOp->getLoc();
      mlir::Value hash = mapping.resolve(lookupOp, lookupOp.getKeys())[0];
      auto* context = getContext();
      auto indexType = rewriter.getIndexType();
      auto htType = util::RefType::get(context, rewriter.getPtrType());

      Value castedPointer = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(context, TupleType::get(context, {htType, indexType})), adaptor.getState());
      Value ht = rewriter.create<util::LoadElementOp>(loc, htType, castedPointer, 0);
      Value htMask = rewriter.create<util::LoadElementOp>(loc, indexType, castedPointer, 1);
      Value buckedPos = rewriter.create<arith::AndIOp>(loc, htMask, hash);
      Value ptr = rewriter.create<util::LoadOp>(loc, rewriter.getPtrType(), ht, buckedPos);
      // Whether the bucket's bloom tag admits the hash goes into the list ref: ScanListLowering skips
      // only the chain walk, as the consumer may have to run for an empty list too (anti and outer
      // joins).
      Value refValid = rewriter.create<util::PtrTagMatches>(loc, rewriter.getI1Type(), ptr, hash);
      ptr = rewriter.create<util::UnTagPtr>(loc, ptr.getType(), ptr);
      Value matches = rewriter.create<util::PackOp>(loc, ValueRange{ptr, hash, refValid});
      mapping.define(lookupOp.getRef(), matches);
      rewriter.replaceTupleStream(lookupOp, mapping);
   }
};

class LookupSegmentTreeViewLowering : public SubOpTupleStreamConsumerConversionPattern<subop::LookupOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::LookupOp>::SubOpTupleStreamConsumerConversionPattern;
   LogicalResult match(subop::LookupOp lookupOp) const override {
      if (!mlir::isa<subop::SegmentTreeViewType>(lookupOp.getState().getType())) return failure();
      return success();
   }

   void rewrite(subop::LookupOp lookupOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto valueMembers = mlir::cast<subop::SegmentTreeViewType>(lookupOp.getState().getType()).getValueMembers();
      mlir::TupleType stateType = mlir::TupleType::get(getContext(), unpackTypes(valueMembers));

      auto loc = lookupOp->getLoc();
      llvm::SmallVector<mlir::Value> unpackedLeft;
      llvm::SmallVector<mlir::Value> unpackedRight;

      rewriter.createOrFold<util::UnPackOp>(unpackedLeft, loc, mapping.resolve(lookupOp, lookupOp.getKeys())[0]);
      rewriter.createOrFold<util::UnPackOp>(unpackedRight, loc, mapping.resolve(lookupOp, lookupOp.getKeys())[1]);
      auto idxLeft = unpackedLeft[0];
      auto idxRight = unpackedRight[0];
      mlir::Value ref;
      if (rewriter.emitsDeviceCode()) {
         // Window frame on the GPU: no tree was built (see CreateSegmentTreeViewLowering) --
         // evaluate rows [from, to] directly with the registered init/combine device functions.
         assert(rewriter.inKernelSegmentTrees.count(adaptor.getState()) && "in-kernel segment tree not registered");
         auto& info = rewriter.inKernelSegmentTrees[adaptor.getState()];
         auto* ctxt = rewriter.getContext();
         auto i64x4 = mlir::TupleType::get(ctxt, {rewriter.getI64Type(), rewriter.getI64Type(), rewriter.getI64Type(), rewriter.getI64Type()});
         mlir::Value tmp, cacheState, cacheMeta;
         rewriter.atStartOf(rewriter.getGPUKernelBody(), [&](SubOpRewriter& rewriter) {
            ref = rewriter.create<util::AllocaOp>(loc, util::RefType::get(typeConverter->convertType(stateType)), mlir::Value());
            tmp = rewriter.create<util::AllocaOp>(loc, util::RefType::get(typeConverter->convertType(stateType)), mlir::Value());
            cacheState = rewriter.create<util::AllocaOp>(loc, util::RefType::get(typeConverter->convertType(stateType)), mlir::Value());
            cacheMeta = rewriter.create<util::AllocaOp>(loc, util::RefType::get(i64x4), mlir::Value());
            mlir::Value zero64 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 0, 64);
            rewriter.create<util::StoreElementOp>(loc, zero64, cacheMeta, 0); // valid = 0
         });
         auto i8BufType = util::BufferType::get(ctxt, rewriter.getI8Type());
         auto lookupFn = deviceFns(rewriter).SegmentTreeNaiveLookup(info.initialFn.getFunctionType(), info.combineFn.getFunctionType());
         mlir::Value flatI8 = rewriter.create<util::BufferCastOp>(loc, i8BufType, adaptor.getState());
         mlir::Value fromI64 = rewriter.create<mlir::arith::IndexCastOp>(loc, rewriter.getI64Type(), idxLeft);
         mlir::Value toI64 = rewriter.create<mlir::arith::IndexCastOp>(loc, rewriter.getI64Type(), idxRight);
         mlir::Value rowSize = rewriter.create<util::SizeOfOp>(loc, rewriter.getIndexType(), info.sourceElementType);
         mlir::Value rowSizeI32 = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getI32Type(), rowSize);
         mlir::Value stateSize = rewriter.create<util::SizeOfOp>(loc, rewriter.getIndexType(), typeConverter->convertType(stateType));
         mlir::Value stateSizeI32 = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getI32Type(), stateSize);
         mlir::Value initPtr = rewriter.create<mlir::func::ConstantOp>(loc, info.initialFn.getFunctionType(), SymbolRefAttr::get(rewriter.getStringAttr(info.initialFn.getSymName())));
         mlir::Value combinePtr = rewriter.create<mlir::func::ConstantOp>(loc, info.combineFn.getFunctionType(), SymbolRefAttr::get(rewriter.getStringAttr(info.combineFn.getSymName())));
         mlir::Value refI8 = rewriter.create<util::GenericMemrefCastOp>(loc, rewriter.getI8PtrType(), ref);
         mlir::Value tmpI8 = rewriter.create<util::GenericMemrefCastOp>(loc, rewriter.getI8PtrType(), tmp);
         mlir::Value cacheStateI8 = rewriter.create<util::GenericMemrefCastOp>(loc, rewriter.getI8PtrType(), cacheState);
         mlir::Value cacheMetaI8 = rewriter.create<util::GenericMemrefCastOp>(loc, rewriter.getI8PtrType(), cacheMeta);
         rewriter.create<mlir::func::CallOp>(loc, lookupFn, mlir::ValueRange{flatI8, fromI64, toI64, rowSizeI32, stateSizeI32, initPtr, combinePtr, refI8, tmpI8, cacheStateI8, cacheMetaI8});
         mapping.define(lookupOp.getRef(), ref);
         rewriter.replaceTupleStream(lookupOp, mapping);
         return;
      }
      rewriter.atStartOf(&rewriter.getCurrentStreamLoc()->getParentOfType<mlir::func::FuncOp>().getFunctionBody().front(), [&](SubOpRewriter& rewriter) {
         ref = rewriter.create<util::AllocaOp>(lookupOp->getLoc(), util::RefType::get(typeConverter->convertType(stateType)), mlir::Value());
      });
      rt::SegmentTreeView::lookup(rewriter, loc)({adaptor.getState(), ref, idxLeft, idxRight});
      mapping.define(lookupOp.getRef(), ref);
      rewriter.replaceTupleStream(lookupOp, mapping);
   }
};

class CreateHashIndexedViewLowering : public SubOpConversionPattern<subop::CreateHashIndexedView> {
   using SubOpConversionPattern<subop::CreateHashIndexedView>::SubOpConversionPattern;
   LogicalResult matchAndRewrite(subop::CreateHashIndexedView createOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto bufferType = mlir::dyn_cast<subop::BufferType>(createOp.getSource().getType());
      if (!bufferType) return failure();
      auto linkIsFirst = bufferType.getMembers().getMembers()[0] == createOp.getLinkMember().getMember();
      auto hashIsSecond = bufferType.getMembers().getMembers()[1] == createOp.getHashMember().getMember();
      if (!linkIsFirst || !hashIsSecond) return failure();

      mlir::Value htView;
      if (createOp->getParentOfType<subop::ExecutionStepOp>().isOnGPU()) {
         // Special case where one op is the entire pipeline implemented in rt, we should be able to launch it as one rt call
         htView = rt::DeviceMemoryFuncs::createHashIndexedView(rewriter, createOp->getLoc())({adaptor.getSource()})[0];
      } else {
         htView = rt::HashIndexedView::build(rewriter, createOp->getLoc())({adaptor.getSource()})[0];
      }
      rewriter.replaceOp(createOp, htView);
      return success();
   }
};

void populateViewsPatternsCPU(PatternRegistrar& patterns) {
   patterns.add<CreateHashIndexedViewLowering>();
   patterns.add<LookupHashIndexedViewLowering>();
   patterns.add<ScanListLowering>();
   patterns.add<CreateSegmentTreeViewLowering>();
   patterns.add<LookupSegmentTreeViewLowering>();
   patterns.add<CreateArrayLowering>();
}
void populateViewsPatternsGPU(PatternRegistrar& patterns) {
   patterns.add<CreateHashIndexedViewLowering>();
   patterns.add<LookupHashIndexedViewLowering>();
   patterns.add<ScanListLowering>();
   patterns.add<CreateSegmentTreeViewLowering>();
   patterns.add<LookupSegmentTreeViewLowering>();
   patterns.add<CreateArrayLowering>();
}

} // namespace lingodb::compiler::subop_to_cf
