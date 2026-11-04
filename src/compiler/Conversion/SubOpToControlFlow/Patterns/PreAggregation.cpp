// Pre-aggregation hash tables (fragment + merged table): create, merge, scan, lookup in the
// merged table. The lookup-or-insert into a fragment is in PreAggregationLookup.cpp, the reduce
// that combines into the entries in ReduceLock.cpp.
#include "../DeviceFunctions.h"
#include "../Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

class CreateOpenHtFragmentLowering : public SubOpConversionPattern<subop::GenericCreateOp> {
   public:
   using SubOpConversionPattern<subop::GenericCreateOp>::SubOpConversionPattern;
   LogicalResult matchAndRewrite(subop::GenericCreateOp createOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      if (!mlir::isa<subop::PreAggrHtFragmentType>(createOp.getType())) return failure();
      const bool usedForGPU = isMovedToDevice(createOp);
      auto t = mlir::cast<subop::PreAggrHtFragmentType>(createOp.getType());
      auto typeSize = rewriter.create<util::SizeOfOp>(createOp->getLoc(), rewriter.getIndexType(), getHtEntryType(t, *typeConverter));
      mlir::Value ptr;
      // A GPU withLock fragment is valid (GroupJoin probe target): the per-entry lock word is part
      // of the value storage (already included in typeSize via getHtEntryType), managed entirely by
      // the generated code (init/acquire/release) -- the runtime fragment class needs no withLock flag.
      auto withLocks = rewriter.create<mlir::arith::ConstantIntOp>(createOp->getLoc(), t.getWithLock(), rewriter.getI1Type());
      if (usedForGPU) {
         // If we are on CPU -> properly construct the class by setting *plain class members*, no heap allocations within class.
         mlir::Value classSize = rewriter.create<mlir::arith::ConstantIndexOp>(createOp->getLoc(), gpuPreAggrFragmentSize);
         ptr = rewriter.create<util::AllocOp>(createOp->getLoc(), rewriter.getI8PtrType(), classSize);
         rt::DeviceMemoryFuncs::initializePreAggrFragmentOnCPU(rewriter, createOp->getLoc())({ptr, typeSize});
      } else {
         ptr = rt::PreAggregationHashtableFragment::create(rewriter, createOp->getLoc())({typeSize, withLocks})[0];
      }
      rewriter.replaceOpWithNewOp<util::GenericMemrefCastOp>(createOp, typeConverter->convertType(t), ptr);
      return mlir::success();
   }
};

class MergePreAggrHashMap : public SubOpConversionPattern<subop::MergeOp> {
   public:
   using SubOpConversionPattern<subop::MergeOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::MergeOp mergeOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      if (!mlir::isa<subop::PreAggrHtType>(mergeOp.getType())) return mlir::failure();
      auto hashMapType = mlir::cast<subop::PreAggrHtType>(mergeOp.getType());
      auto ptrType = util::RefType::get(getContext(), IntegerType::get(getContext(), 8));
      auto loc = mergeOp->getLoc();
      mlir::func::FuncOp combineFn;
      mlir::func::FuncOp eqFn;
      static size_t id = 0;
      ModuleOp parentModule = mergeOp->getParentOfType<ModuleOp>();
      EntryStorageHelper keyStorageHelper(mergeOp, hashMapType.getKeyMembers(), false, typeConverter);
      EntryStorageHelper valStorageHelper(mergeOp, hashMapType.getValueMembers(), hashMapType.hasLock(), typeConverter);

      rewriter.atStartOf(parentModule.getBody(), [&](SubOpRewriter& rewriter) {
         eqFn = rewriter.create<mlir::func::FuncOp>(parentModule.getLoc(), "optimistic_ht_eq_fn" + std::to_string(id++), mlir::FunctionType::get(getContext(), TypeRange({ptrType, ptrType}), TypeRange(rewriter.getI1Type())));
         combineFn = rewriter.create<mlir::func::FuncOp>(parentModule.getLoc(), "optimistic_ht_combine_fn" + std::to_string(id++), mlir::FunctionType::get(getContext(), TypeRange({ptrType, ptrType}), TypeRange()));
      });
      {
         auto* funcBody = new Block;
         Value left = funcBody->addArgument(ptrType, loc);
         Value right = funcBody->addArgument(ptrType, loc);
         combineFn.getBody().push_back(funcBody);
         rewriter.atStartOf(funcBody, [&](SubOpRewriter& rewriter) {
            if (!mergeOp.getCombineFn().empty()) {
               auto kvType = getHtKVType(hashMapType, *typeConverter);
               auto kvPtrType = util::RefType::get(context, kvType);
               left = rewriter.create<util::GenericMemrefCastOp>(mergeOp->getLoc(), kvPtrType, left);
               right = rewriter.create<util::GenericMemrefCastOp>(mergeOp->getLoc(), kvPtrType, right);

               left = rewriter.create<util::TupleElementPtrOp>(loc, util::RefType::get(context, kvType.getType(1)), left, 1);
               right = rewriter.create<util::TupleElementPtrOp>(loc, util::RefType::get(context, kvType.getType(1)), right, 1);
               Value dest = left;
               auto leftValues = valStorageHelper.getValueMap(left, rewriter, loc);
               auto rightValues = valStorageHelper.getValueMap(right, rewriter, loc);
               llvm::SmallVector<mlir::Value> args;
               args.insert(args.end(), leftValues.begin(), leftValues.end());
               args.insert(args.end(), rightValues.begin(), rightValues.end());
               assert(!mergeOp.getCombineFn().empty());
               assert(mergeOp.getCombineFn().front().getNumArguments() == args.size());
               for (size_t i = 0; i < args.size(); i++) {
                  auto expectedType = mergeOp.getCombineFn().front().getArgument(i).getType();
                  if (args[i].getType() != expectedType) {
                     args[i] = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, expectedType, args[i]).getResult(0);
                  }
               }
               Block* sortLambda = &mergeOp.getCombineFn().front();
               rewriter.inlineBlock<tuples::ReturnOpAdaptor>(sortLambda, args, [&](tuples::ReturnOpAdaptor adaptor) {
                  valStorageHelper.storeOrderedValues(dest, adaptor.getResults(), rewriter, loc);
               });
            }
            rewriter.create<mlir::func::ReturnOp>(loc);
         });
      }
      {
         auto* funcBody = new Block;
         Value left = funcBody->addArgument(ptrType, loc);
         Value right = funcBody->addArgument(ptrType, loc);
         eqFn.getBody().push_back(funcBody);
         rewriter.atStartOf(funcBody, [&](SubOpRewriter& rewriter) {
            auto leftKeys = keyStorageHelper.getValueMap(left, rewriter, loc);
            auto rightKeys = keyStorageHelper.getValueMap(right, rewriter, loc);
            llvm::SmallVector<mlir::Value> args;
            args.insert(args.end(), leftKeys.begin(), leftKeys.end());
            args.insert(args.end(), rightKeys.begin(), rightKeys.end());
            auto res = inlineBlock(&mergeOp.getEqFn().front(), rewriter, args)[0];
            rewriter.create<mlir::func::ReturnOp>(loc, res);
         });
      }
      Value combineFnPtr = rewriter.create<mlir::func::ConstantOp>(loc, combineFn.getFunctionType(), SymbolRefAttr::get(rewriter.getStringAttr(combineFn.getSymName())));
      Value eqFnPtr = rewriter.create<mlir::func::ConstantOp>(loc, eqFn.getFunctionType(), SymbolRefAttr::get(rewriter.getStringAttr(eqFn.getSymName())));
      mlir::Value merged = rt::PreAggregationHashtable::merge(rewriter, mergeOp->getLoc())(mlir::ValueRange{adaptor.getThreadLocal(), eqFnPtr, combineFnPtr})[0];
      merged = rewriter.create<util::GenericMemrefCastOp>(mergeOp->getLoc(), typeConverter->convertType(mergeOp.getType()), merged);
      rewriter.replaceOp(mergeOp, merged);
      return mlir::success();
   }
};

class ScanPreAggrHtLowering : public SubOpConversionPattern<subop::ScanRefsOp> {
   public:
   using SubOpConversionPattern<subop::ScanRefsOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanRefsOp scanRefsOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      if (!mlir::isa<subop::PreAggrHtType>(scanRefsOp.getState().getType())) return failure();
      auto hashMapType = mlir::cast<subop::PreAggrHtType>(scanRefsOp.getState().getType());
      ColumnMapping mapping;
      auto loc = scanRefsOp->getLoc();
      Value it;
      if (mlir::isa_and_nonnull<subop::StateContextSwitchOp>(scanRefsOp.getState().getDefiningOp())) {
         Value size = rewriter.create<util::SizeOfOp>(loc, rewriter.getIndexType(), getHtEntryType(hashMapType, *typeConverter));
         size = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getI32Type(), size);
         it = rt::DeviceMemoryFuncs::createHTiteratorOnCPU(rewriter, loc)({adaptor.getState(), size})[0];
      } else {
         it = rt::PreAggregationHashtable::createIterator(rewriter, loc)({adaptor.getState()})[0];
      }
      auto kvPtrType = util::RefType::get(getContext(), getHtKVType(hashMapType, *typeConverter));
      implementBufferIteration(scanRefsOp->hasAttr("parallel"), it, util::RefType::get(getContext(), getHtEntryType(hashMapType, *typeConverter)), loc, rewriter, *typeConverter, scanRefsOp.getOperation(), [&](SubOpRewriter& rewriter, mlir::Value ptr) {
         ptr = rewriter.create<util::LoadOp>(loc, ptr, mlir::Value());
         auto kvPtr = rewriter.create<util::TupleElementPtrOp>(loc, kvPtrType, ptr, 2);
         mapping.define(scanRefsOp.getRef(), kvPtr);
         rewriter.replaceTupleStream(scanRefsOp, mapping);
      });
      return success();
   }
};

class ScanPreAggregationHtListLowering : public SubOpConversionPattern<subop::ScanListOp> {
   public:
   using SubOpConversionPattern<subop::ScanListOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanListOp scanOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto listType = mlir::dyn_cast_or_null<subop::ListType>(scanOp.getList().getType());
      if (!listType) return mlir::failure();
      bool onlyValues = false;
      subop::PreAggrHtType hashmapType;
      if (auto lookupRefType = mlir::dyn_cast_or_null<subop::LookupEntryRefType>(listType.getT())) {
         hashmapType = mlir::dyn_cast_or_null<subop::PreAggrHtType>(lookupRefType.getState());
         onlyValues = true;
      } else if (auto entryRefType = mlir::dyn_cast_or_null<subop::PreAggrHTEntryRefType>(listType.getT())) {
         hashmapType = entryRefType.getHashMap();
      }

      if (!hashmapType) return mlir::failure();
      auto loc = scanOp.getLoc();
      ColumnMapping mapping;
      auto cond = rewriter.create<util::IsRefValidOp>(loc, rewriter.getI1Type(), adaptor.getList());
      auto ifOp = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{}, cond);
      auto htEntryType = getHtEntryType(hashmapType, *typeConverter);
      auto htEntryPtrType = util::RefType::get(getContext(), htEntryType);
      auto kvPtrType = util::RefType::get(getContext(), getHtKVType(hashmapType, *typeConverter));
      auto valPtrType = util::RefType::get(getContext(), mlir::TupleType::get(getContext(), unpackTypes(hashmapType.getValueMembers())));
      ifOp.ensureTerminator(ifOp.getThenRegion(), rewriter, scanOp->getLoc());
      rewriter.atStartOf(&ifOp.getThenRegion().front(), [&](SubOpRewriter& rewriter) {
         Value ptr = rewriter.create<util::GenericMemrefCastOp>(loc, htEntryPtrType, adaptor.getList());
         auto kvPtr = rewriter.create<util::TupleElementPtrOp>(loc, kvPtrType, ptr, 2);
         if (onlyValues) {
            auto valuePtr = rewriter.create<util::TupleElementPtrOp>(loc, valPtrType, kvPtr, 1);
            mapping.define(scanOp.getElem(), valuePtr);
         } else {
            mapping.define(scanOp.getElem(), kvPtr);
         }
         rewriter.replaceTupleStream(scanOp, mapping);
      });
      return success();
   }
};

class PureLookupPreAggregationHtLowering : public SubOpTupleStreamConsumerConversionPattern<subop::LookupOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::LookupOp>::SubOpTupleStreamConsumerConversionPattern;
   LogicalResult match(subop::LookupOp lookupOp) const override {
      if (!mlir::isa<subop::PreAggrHtType>(lookupOp.getState().getType())) return failure();
      return success();
   }

   void rewrite(subop::LookupOp lookupOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      subop::PreAggrHtType htStateType = mlir::cast<subop::PreAggrHtType>(lookupOp.getState().getType());
      EntryStorageHelper keyStorageHelper(lookupOp, htStateType.getKeyMembers(), false, typeConverter);
      EntryStorageHelper valStorageHelper(lookupOp, htStateType.getValueMembers(), htStateType.hasLock(), typeConverter);
      auto lookupKey = mapping.resolve(lookupOp, lookupOp.getKeys());

      mlir::Value hash = hashKeys(lookupKey, rewriter, lookupOp->getLoc());
      ASSERT_WITH_OP(!lookupOp.getEqFn().empty(), lookupOp, "LookupOp must have an equality function");
      auto equalFnBuilder = [&lookupOp](mlir::OpBuilder& rewriter, EntryStorageHelper::LazyValueMap left, llvm::SmallVector<Value> right) -> Value {
         llvm::SmallVector<mlir::Value> arguments;
         arguments.insert(arguments.end(), left.begin(), left.end());
         arguments.insert(arguments.end(), right.begin(), right.end());
         auto res = inlineBlock(&lookupOp.getEqFn().front(), rewriter, arguments);
         return res[0];
      };
      auto loc = lookupOp->getLoc();
      Value hashed = hash;
      auto* context = rewriter.getContext();
      auto entryType = getHtEntryType(htStateType, *typeConverter);
      auto i8PtrType = util::RefType::get(context, IntegerType::get(context, 8));

      auto idxType = rewriter.getIndexType();
      auto kvType = getHtKVType(htStateType, *typeConverter);
      auto kvPtrType = util::RefType::get(context, kvType);
      auto keyPtrType = keyStorageHelper.getRefType();
      Type bucketPtrType = util::RefType::get(context, entryType);

      mlir::Value partition = rewriter.create<mlir::arith::AndIOp>(loc, hashed, rewriter.create<mlir::arith::ConstantIndexOp>(loc, (rewriter.inGPUStep() ? gpuRT::PreAggregationHashtableFragment::outputPartitionMask : 64 - 1)));
      Type partitionHtType = mlir::TupleType::get(rewriter.getContext(), {util::RefType::get(context, bucketPtrType), rewriter.getIndexType()});
      Value preaggregationHt = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(context, partitionHtType), adaptor.getState());
      Value partitionHt = rewriter.create<util::LoadOp>(loc, preaggregationHt, partition);
      auto unpacked = rewriter.create<util::UnPackOp>(loc, partitionHt).getResults();
      Value ht = unpacked[0];
      Value htMask = unpacked[1];
      Value position = rewriter.create<arith::AndIOp>(loc, htMask, rewriter.create<arith::ShRUIOp>(loc, hashed, rewriter.create<mlir::arith::ConstantIndexOp>(loc, (rewriter.inGPUStep() ? gpuRT::PreAggregationHashtableFragment::outputShift : 6))));
      Value ptr = rewriter.create<util::LoadOp>(loc, bucketPtrType, ht, position);
      Value tagMatches;
      if (!kGpuPreAggrHtTaggedHeads && rewriter.inGPUStep()) {
         // The GPU merge stores plain chain heads: nothing to match and nothing to untag.
         tagMatches = rewriter.create<arith::ConstantOp>(loc, rewriter.getIntegerAttr(rewriter.getI1Type(), 1));
      } else {
         tagMatches = rewriter.create<util::PtrTagMatches>(loc, rewriter.getI1Type(), ptr, hashed);
         ptr = rewriter.create<util::UnTagPtr>(loc, ptr.getType(), ptr);
      }
      Value trueValue = rewriter.create<arith::ConstantOp>(loc, rewriter.getIntegerAttr(rewriter.getI1Type(), 1));
      Value falseValue = rewriter.create<arith::ConstantOp>(loc, rewriter.getIntegerAttr(rewriter.getI1Type(), 0));
      auto ifOpOuter = rewriter.create<mlir::scf::IfOp>(
         loc, tagMatches, [&](mlir::OpBuilder& builder1, mlir::Location loc) {
            auto whileOp = rewriter.create<scf::WhileOp>(loc, bucketPtrType, ValueRange({ptr}));
            Block* before = new Block;
            whileOp.getBefore().push_back(before);
            before->addArgument(bucketPtrType, loc);
            Block* after = new Block;
            whileOp.getAfter().push_back(after);
            after->addArgument(bucketPtrType, loc);
            rewriter.atStartOf(before, [&](SubOpRewriter& rewriter) {
               Value currEntryPtr = before->getArgument(0);
               Value ptr = currEntryPtr;
               //    if (*ptr != nullptr){
               Value cmp = rewriter.create<util::IsRefValidOp>(loc, rewriter.getI1Type(), currEntryPtr);
               auto ifOp = rewriter.create<scf::IfOp>(
                  loc, cmp, [&](OpBuilder& b, Location loc) {
                     Value entryHash = rewriter.create<util::LoadElementOp>(loc, idxType, currEntryPtr, 1);
                     Value hashMatches = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, entryHash,hashed);
                     auto ifOpH = b.create<scf::IfOp>(
                        loc, hashMatches, [&](OpBuilder& b, Location loc) {
                           Value kvAddress = rewriter.create<util::TupleElementPtrOp>(loc, kvPtrType, currEntryPtr, 2);
                           Value keyRef = rewriter.create<util::TupleElementPtrOp>(loc, keyPtrType, kvAddress, 0);
                           auto keyValues=keyStorageHelper.getValueMap(keyRef,rewriter,loc);
                           Value keyMatches = equalFnBuilder(b, keyValues, lookupKey);
                           auto ifOp2 = b.create<scf::IfOp>(
                              loc, keyMatches, [&](OpBuilder& b, Location loc) {


                                 b.create<scf::YieldOp>(loc, ValueRange{falseValue, ptr}); }, [&](OpBuilder& b, Location loc) {
                                 //          ptr = &entry.next
                                 Value newEntryPtr=b.create<util::LoadElementOp> (loc, i8PtrType, currEntryPtr, 0);
                                 Value newPtr=b.create<util::GenericMemrefCastOp>(loc, bucketPtrType,newEntryPtr);
                                 //          yield ptr,done=false
                                 b.create<scf::YieldOp>(loc, ValueRange{trueValue, newPtr }); });
                           b.create<scf::YieldOp>(loc, ifOp2.getResults());
                        }, [&](OpBuilder& b, Location loc) {
                           //          ptr = &entry.next
                           Value newEntryPtr=b.create<util::LoadElementOp> (loc, i8PtrType, currEntryPtr, 0);
                           Value newPtr=b.create<util::GenericMemrefCastOp>(loc, bucketPtrType,newEntryPtr);
                           //          yield ptr,done=false
                           b.create<scf::YieldOp>(loc, ValueRange{trueValue, newPtr });});
                     b.create<scf::YieldOp>(loc, ifOpH.getResults()); }, [&](OpBuilder& b, Location loc) { b.create<scf::YieldOp>(loc, ValueRange{falseValue, ptr}); });

               Value done = ifOp.getResult(0);
               Value newPtr = ifOp.getResult(1);
               rewriter.create<scf::ConditionOp>(loc, done, ValueRange({newPtr}));
            });
            rewriter.atStartOf(after, [&](SubOpRewriter& rewriter) {
               rewriter.create<scf::YieldOp>(loc, after->getArguments());
            });
            rewriter.create<scf::YieldOp>(loc, ValueRange{whileOp.getResult(0)}); },
         [&](mlir::OpBuilder& builder1, mlir::Location loc) {
            Value invalidPtr = rewriter.create<util::InvalidRefOp>(loc, bucketPtrType);
            rewriter.create<scf::YieldOp>(loc, ValueRange{invalidPtr});
         });

      Value currEntryPtr = ifOpOuter.getResult(0);
      currEntryPtr = rewriter.create<util::GenericMemrefCastOp>(loc, rewriter.getPtrType(), currEntryPtr);
      mapping.define(lookupOp.getRef(), currEntryPtr);
      rewriter.replaceTupleStream(lookupOp, mapping);
   }
};

class PreAggrHtRefGatherOpLowering : public SubOpTupleStreamConsumerConversionPattern<subop::GatherOp, 2> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::GatherOp, 2>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::GatherOp gatherOp) const override {
      auto refType = gatherOp.getRef().getColumn().type;
      auto referenceType = mlir::dyn_cast_or_null<subop::PreAggrHTEntryRefType>(refType);
      if (!referenceType) { return failure(); }
      return success();
   }

   void rewrite(subop::GatherOp gatherOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto refType = gatherOp.getRef().getColumn().type;
      auto referenceType = mlir::cast<subop::PreAggrHTEntryRefType>(refType);
      auto keyMembers = referenceType.getHashMap().getKeyMembers();
      auto valMembers = referenceType.getHashMap().getValueMembers();
      auto loc = gatherOp->getLoc();
      EntryStorageHelper keyStorageHelper(gatherOp, keyMembers, false, typeConverter);
      EntryStorageHelper valStorageHelper(gatherOp, valMembers, referenceType.hasLock(), typeConverter);
      auto ref = mapping.resolve(gatherOp, gatherOp.getRef());
      auto keyRef = rewriter.create<util::TupleElementPtrOp>(loc, keyStorageHelper.getRefType(), ref, 0);
      auto valRef = rewriter.create<util::TupleElementPtrOp>(loc, valStorageHelper.getRefType(), ref, 1);
      keyStorageHelper.loadIntoColumns(gatherOp.getMapping(), mapping, keyRef, rewriter, loc);
      valStorageHelper.loadIntoColumns(gatherOp.getMapping(), mapping, valRef, rewriter, loc);
      rewriter.replaceTupleStream(gatherOp, mapping);
   }
};

class UnwrapOptionalPreAggregationHtRefLowering : public SubOpTupleStreamConsumerConversionPattern<subop::UnwrapOptionalRefOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::UnwrapOptionalRefOp>::SubOpTupleStreamConsumerConversionPattern;
   LogicalResult match(subop::UnwrapOptionalRefOp op) const override {
      auto optionalType = mlir::dyn_cast_or_null<subop::OptionalType>(op.getOptionalRef().getColumn().type);
      if (!optionalType) return failure();
      auto lookupRefType = mlir::dyn_cast_or_null<subop::LookupEntryRefType>(optionalType.getT());
      if (!lookupRefType) return failure();
      auto hashmapType = mlir::dyn_cast_or_null<subop::PreAggrHtType>(lookupRefType.getState());
      if (!hashmapType) return failure();
      return success();
   }

   void rewrite(subop::UnwrapOptionalRefOp op, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto optionalType = mlir::cast<subop::OptionalType>(op.getOptionalRef().getColumn().type);
      auto lookupRefType = mlir::cast<subop::LookupEntryRefType>(optionalType.getT());
      auto hashmapType = mlir::cast<subop::PreAggrHtType>(lookupRefType.getState());
      auto loc = op.getLoc();
      auto cond = rewriter.create<util::IsRefValidOp>(loc, rewriter.getI1Type(), mapping.resolve(op, op.getOptionalRef()));
      auto ifOp = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{}, cond);
      auto htEntryType = getHtEntryType(hashmapType, *typeConverter);
      auto htEntryPtrType = util::RefType::get(getContext(), htEntryType);
      auto kvPtrType = util::RefType::get(getContext(), getHtKVType(hashmapType, *typeConverter));
      EntryStorageHelper valStorageHelper(op, hashmapType.getValueMembers(), hashmapType.hasLock(), typeConverter);
      auto valPtrType = valStorageHelper.getRefType();
      ifOp.ensureTerminator(ifOp.getThenRegion(), rewriter, op->getLoc());
      rewriter.atStartOf(&ifOp.getThenRegion().front(), [&](SubOpRewriter& rewriter) {
         Value ptr = rewriter.create<util::GenericMemrefCastOp>(loc, htEntryPtrType, mapping.resolve(op, op.getOptionalRef()));
         auto kvPtr = rewriter.create<util::TupleElementPtrOp>(loc, kvPtrType, ptr, 2);
         auto valuePtr = rewriter.create<util::TupleElementPtrOp>(loc, valPtrType, kvPtr, 1);
         mapping.define(op.getRef(), valuePtr);
         rewriter.replaceTupleStream(op, mapping);
      });
   }
};

class ScanPreAggrHtLoweringGPU : public SubOpConversionPattern<subop::ScanRefsOp> {
   public:
   using SubOpConversionPattern<subop::ScanRefsOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanRefsOp scanRefsOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      if (!mlir::isa<subop::PreAggrHtType>(scanRefsOp.getState().getType())) return failure();
      auto hashMapType = mlir::cast<subop::PreAggrHtType>(scanRefsOp.getState().getType());
      auto loc = scanRefsOp->getLoc();
      auto* ctxt = scanRefsOp->getContext();
      rewriter.inGPUKernelBody([&](SubOpRewriter& rewriter) {
         rewriter.loadGPUStepContext(loc, typeConverter);

         mlir::Value htDevicePtr = rewriter.getMapped(scanRefsOp.getState());
         auto entryRefType = util::RefType::get(ctxt, getHtEntryType(hashMapType, *typeConverter));
         auto kvPtrType = util::RefType::get(ctxt, getHtKVType(hashMapType, *typeConverter));

         // Iterate the merged PreAggregationHashtable's flat `buffer`
         // (populated incrementally during the merge kernel), one entry per
         // lane. Walking the partitioned hashtable instead would be O(Σ
         // hashMask_i + 1), which scales with the pre-merge entry count
         // (i.e. with input size) rather than the unique-group count.
         //
         // Two device helpers expose the buffer:
         //   getMergedHTBufferLen(ht)      -> i32   total live entries
         //   getMergedHTBufferEntry(ht, i) -> i8*   i-th Entry pointer
         //
         // The launch below decides how many threads stride over the buffer.
         mlir::func::FuncOp getBufferLenFunc = deviceFns(rewriter).getMergedHTBufferLen();
         mlir::func::FuncOp getBufferEntryFunc = deviceFns(rewriter).getMergedHTBufferEntry();

         mlir::Value htAsI8 = rewriter.create<util::GenericMemrefCastOp>(loc, rewriter.getI8PtrType(), htDevicePtr);
         mlir::Value lenI32 = rewriter.create<mlir::func::CallOp>(loc, getBufferLenFunc, mlir::ValueRange{htAsI8}).getResult(0);
         mlir::Value lenIdx = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), lenI32);
         // Grid-stride over the flat buffer; with a single block it is that block's threads
         // striding by blockDim, so it is correct for any launch shape.
         auto [globalId, gridStride] = getGPUGridStride(rewriter, loc);
         auto forOp = rewriter.create<scf::ForOp>(loc, globalId, lenIdx, gridStride);
         rewriter.atStartOf(forOp.getBody(), [&](SubOpRewriter& rewriter) {
            mlir::Value idxI32 = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), forOp.getInductionVar());
            mlir::Value entryI8 = rewriter.create<mlir::func::CallOp>(loc, getBufferEntryFunc, mlir::ValueRange{htAsI8, idxI32}).getResult(0);
            mlir::Value entryPtr = rewriter.create<util::GenericMemrefCastOp>(loc, entryRefType, entryI8);
            mlir::Value kvPtr = rewriter.create<util::TupleElementPtrOp>(loc, kvPtrType, entryPtr, 2);
            ColumnMapping mapping;
            mapping.define(scanRefsOp.getRef(), kvPtr);
            rewriter.replaceTupleStream(scanRefsOp, mapping);
         });
      });
      rewriter.finalizeAndLaunchGPUKernel(loc);
      mlir::Value context = rewriter.storeGPUStepContext(loc);
      mlir::Value stream = rt::DeviceMemoryFuncs::getThreadStream(rewriter, loc)({})[0];
      // The whole device: a result table written here takes rows from every warp (per-warp builders,
      // or a row-indexed table that reserves each row for all columns at once).
      mlir::Value gridDim = rewriter.create<arith::ConstantIntOp>(loc, -1, 32);
      mlir::Value blockDim = rewriter.create<arith::ConstantIntOp>(loc, -1, 32);
      rewriter.callGPUStepWrapper(loc, context, gridDim, blockDim, stream);
      return success();
      /*
         auto kvPtrType = util::RefType::get(getContext(), getHtKVType(hashMapType, *typeConverter));
         implementBufferIteration(scanRefsOp->hasAttr("parallel"), it, util::RefType::get(getContext(), getHtEntryType(hashMapType, *typeConverter)), loc, rewriter, *typeConverter, scanRefsOp.getOperation(), [&](SubOpRewriter& rewriter, mlir::Value ptr) {
            ptr = rewriter.create<util::LoadOp>(loc, ptr, mlir::Value());
            auto kvPtr = rewriter.create<util::TupleElementPtrOp>(loc, kvPtrType, ptr, 2);
            mapping.define(scanRefsOp.getRef(), kvPtr);
            rewriter.replaceTupleStream(scanRefsOp, mapping);
         });
         */
   }
};

void populatePreAggregationPatternsCPU(PatternRegistrar& patterns) {
   patterns.add<CreateOpenHtFragmentLowering>();
   addPreAggrFragmentLookupPatternCPU(patterns);
   patterns.add<MergePreAggrHashMap>();
   patterns.add<ScanPreAggrHtLowering>();
   patterns.add<PreAggrHtRefGatherOpLowering>();
   patterns.add<PureLookupPreAggregationHtLowering>();
   patterns.add<UnwrapOptionalPreAggregationHtRefLowering>();
   patterns.add<ScanPreAggregationHtListLowering>();
}
void populatePreAggregationPatternsGPU(PatternRegistrar& patterns) {
   patterns.add<CreateOpenHtFragmentLowering>();
   addPreAggrFragmentLookupPatternGPU(patterns);
   patterns.add<MergePreAggrHashMap>();
   patterns.add<ScanPreAggrHtLoweringGPU>();
   patterns.add<PreAggrHtRefGatherOpLowering>();
   patterns.add<PureLookupPreAggregationHtLowering>();
   patterns.add<UnwrapOptionalPreAggregationHtRefLowering>();
   patterns.add<ScanPreAggregationHtListLowering>();
}

} // namespace lingodb::compiler::subop_to_cf
