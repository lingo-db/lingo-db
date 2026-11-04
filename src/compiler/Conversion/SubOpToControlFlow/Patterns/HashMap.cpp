// Hash maps: create, lookup(-or-insert), scan, gather, merge.
#include "../Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

class CreateHashMapLowering : public SubOpConversionPattern<subop::GenericCreateOp> {
   public:
   using SubOpConversionPattern<subop::GenericCreateOp>::SubOpConversionPattern;
   LogicalResult matchAndRewrite(subop::GenericCreateOp createOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      if (!mlir::isa<subop::HashMapType>(createOp.getType())) return failure();
      auto t = mlir::cast<subop::HashMapType>(createOp.getType());

      auto typeSize = rewriter.create<util::SizeOfOp>(createOp->getLoc(), rewriter.getIndexType(), getHtEntryType(t, *typeConverter));
      Value initialCapacity = rewriter.create<arith::ConstantIndexOp>(createOp->getLoc(), 4);
      auto ptr = rt::Hashtable::create(rewriter, createOp->getLoc())({typeSize, initialCapacity})[0];
      rewriter.replaceOp(createOp, ptr);
      return mlir::success();
   }
};

class MergeThreadLocalHashMap : public SubOpConversionPattern<subop::MergeOp> {
   public:
   using SubOpConversionPattern<subop::MergeOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::MergeOp mergeOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      if (!mlir::isa<subop::HashMapType>(mergeOp.getType())) return mlir::failure();
      auto hashMapType = mlir::cast<subop::HashMapType>(mergeOp.getType());
      auto ptrType = util::RefType::get(getContext(), IntegerType::get(getContext(), 8));
      auto loc = mergeOp->getLoc();
      mlir::func::FuncOp combineFn;
      mlir::func::FuncOp eqFn;
      static size_t id = 0;
      ModuleOp parentModule = mergeOp->getParentOfType<ModuleOp>();
      EntryStorageHelper keyStorageHelper(mergeOp, hashMapType.getKeyMembers(), false, typeConverter);
      EntryStorageHelper valStorageHelper(mergeOp, hashMapType.getValueMembers(), hashMapType.hasLock(), typeConverter);

      rewriter.atStartOf(parentModule.getBody(), [&](SubOpRewriter& rewriter) {
         eqFn = rewriter.create<mlir::func::FuncOp>(parentModule.getLoc(), "hashmap_eq_fn" + std::to_string(id++), mlir::FunctionType::get(getContext(), TypeRange({ptrType, ptrType}), TypeRange(rewriter.getI1Type())));
         combineFn = rewriter.create<mlir::func::FuncOp>(parentModule.getLoc(), "hashmap_combine_fn" + std::to_string(id++), mlir::FunctionType::get(getContext(), TypeRange({ptrType, ptrType}), TypeRange()));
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
      mlir::Value merged = rt::Hashtable::merge(rewriter, mergeOp->getLoc())(mlir::ValueRange{adaptor.getThreadLocal(), eqFnPtr, combineFnPtr})[0];
      merged = rewriter.create<util::GenericMemrefCastOp>(mergeOp->getLoc(), typeConverter->convertType(mergeOp.getType()), merged);
      rewriter.replaceOp(mergeOp, merged);
      return mlir::success();
   }
};

class ScanHashMapLowering : public SubOpConversionPattern<subop::ScanRefsOp> {
   public:
   using SubOpConversionPattern<subop::ScanRefsOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanRefsOp scanRefsOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      if (!mlir::isa<subop::HashMapType>(scanRefsOp.getState().getType())) return failure();
      auto hashMapType = mlir::cast<subop::HashMapType>(scanRefsOp.getState().getType());
      ColumnMapping mapping;
      auto loc = scanRefsOp->getLoc();
      auto it = rt::Hashtable::createIterator(rewriter, loc)({adaptor.getState()})[0];
      auto kvPtrType = util::RefType::get(getContext(), getHtKVType(hashMapType, *typeConverter));
      implementBufferIteration(scanRefsOp->hasAttr("parallel"), it, getHtEntryType(hashMapType, *typeConverter), loc, rewriter, *typeConverter, scanRefsOp.getOperation(), [&](SubOpRewriter& rewriter, mlir::Value ptr) {
         auto kvPtr = rewriter.create<util::TupleElementPtrOp>(loc, kvPtrType, ptr, 2);
         mapping.define(scanRefsOp.getRef(), kvPtr);
         rewriter.replaceTupleStream(scanRefsOp, mapping);
      });
      return success();
   }
};

class ScanHashMapListLowering : public SubOpConversionPattern<subop::ScanListOp> {
   public:
   using SubOpConversionPattern<subop::ScanListOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanListOp scanOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto listType = mlir::dyn_cast_or_null<subop::ListType>(scanOp.getList().getType());
      if (!listType) return mlir::failure();
      bool onlyValues = false;
      subop::HashMapType hashmapType;
      if (auto lookupRefType = mlir::dyn_cast_or_null<subop::LookupEntryRefType>(listType.getT())) {
         hashmapType = mlir::dyn_cast_or_null<subop::HashMapType>(lookupRefType.getState());
         onlyValues = true;
      } else if (auto entryRefType = mlir::dyn_cast_or_null<subop::HashMapEntryRefType>(listType.getT())) {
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

class PureLookupHashMapLowering : public SubOpTupleStreamConsumerConversionPattern<subop::LookupOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::LookupOp>::SubOpTupleStreamConsumerConversionPattern;
   LogicalResult match(subop::LookupOp lookupOp) const override {
      if (!mlir::isa<subop::HashMapType>(lookupOp.getState().getType())) return failure();
      return success();
   }

   void rewrite(subop::LookupOp lookupOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      subop::HashMapType htStateType = mlir::cast<subop::HashMapType>(lookupOp.getState().getType());
      EntryStorageHelper keyStorageHelper(lookupOp, htStateType.getKeyMembers(), false, typeConverter);
      EntryStorageHelper valStorageHelper(lookupOp, htStateType.getValueMembers(), htStateType.hasLock(), typeConverter);
      auto lookupKey = mapping.resolve(lookupOp, lookupOp.getKeys());
      mlir::Value hash = hashKeys(lookupKey, rewriter, lookupOp->getLoc());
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
      auto entryPtrType = util::RefType::get(context, entryType);
      auto htType = util::RefType::get(context, entryPtrType);

      Value castedState = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(getContext(), mlir::TupleType::get(getContext(), {htType, rewriter.getIndexType()})), adaptor.getState());
      Value ht = rewriter.create<util::LoadElementOp>(loc, htType, castedState, 0);
      Value htMask = rewriter.create<util::LoadElementOp>(loc, rewriter.getIndexType(), castedState, 1);

      Value trueValue = rewriter.create<arith::ConstantOp>(loc, rewriter.getIntegerAttr(rewriter.getI1Type(), 1));
      Value falseValue = rewriter.create<arith::ConstantOp>(loc, rewriter.getIntegerAttr(rewriter.getI1Type(), 0));

      //position = hash & hashTableMask
      Value position = rewriter.create<arith::AndIOp>(loc, htMask, hashed);
      // ptr = &hashtable[position]
      Type bucketPtrType = util::RefType::get(context, entryType);
      Value ptr = rewriter.create<util::LoadOp>(loc, bucketPtrType, ht, position);
      Value tagMatches = rewriter.create<util::PtrTagMatches>(loc, rewriter.getI1Type(), ptr, hashed);
      ptr = rewriter.create<util::UnTagPtr>(loc, ptr.getType(), ptr);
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
               Value entryHash=rewriter.create<util::LoadElementOp>(loc, idxType, currEntryPtr, 1);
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
                           Value newEntryPtr=b.create<util::LoadElementOp>(loc, i8PtrType, currEntryPtr, 0);
                           Value newPtr=b.create<util::GenericMemrefCastOp>(loc, bucketPtrType,newEntryPtr);
                           //          yield ptr,done=false
                           b.create<scf::YieldOp>(loc, ValueRange{trueValue, newPtr }); });
                     b.create<scf::YieldOp>(loc, ifOp2.getResults());
                  }, [&](OpBuilder& b, Location loc) {
                     //          ptr = &entry.next
                     Value newEntryPtr=b.create<util::LoadElementOp>(loc, i8PtrType, currEntryPtr, 0);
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

class LookupHashMapLowering : public SubOpTupleStreamConsumerConversionPattern<subop::LookupOrInsertOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::LookupOrInsertOp>::SubOpTupleStreamConsumerConversionPattern;
   LogicalResult match(subop::LookupOrInsertOp lookupOp) const override {
      if (!mlir::isa<subop::HashMapType>(lookupOp.getState().getType())) return failure();
      return success();
   }

   void rewrite(subop::LookupOrInsertOp lookupOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      subop::HashMapType htStateType = mlir::cast<subop::HashMapType>(lookupOp.getState().getType());
      EntryStorageHelper keyStorageHelper(lookupOp, htStateType.getKeyMembers(), false, typeConverter);
      EntryStorageHelper valStorageHelper(lookupOp, htStateType.getValueMembers(), htStateType.hasLock(), typeConverter);
      auto lookupKey = mapping.resolve(lookupOp, lookupOp.getKeys());

      mlir::Value hash = hashKeys(lookupKey, rewriter, lookupOp->getLoc());
      mlir::Value hashTable = adaptor.getState();
      auto equalFnBuilder = [&lookupOp](mlir::OpBuilder& rewriter, EntryStorageHelper::LazyValueMap left, llvm::SmallVector<Value> right) -> Value {
         llvm::SmallVector<mlir::Value> arguments;
         arguments.insert(arguments.end(), left.begin(), left.end());
         arguments.insert(arguments.end(), right.begin(), right.end());
         auto res = inlineBlock(&lookupOp.getEqFn().front(), rewriter, arguments);
         return res[0];
      };
      auto initValBuilder = [&lookupOp, this](SubOpRewriter& rewriter) -> llvm::SmallVector<mlir::Value> {
         llvm::SmallVector<mlir::Value> res;
         rewriter.inlineBlock<tuples::ReturnOpAdaptor>(&lookupOp.getInitFn().front(), {}, [&](tuples::ReturnOpAdaptor adaptor) {
            res = llvm::SmallVector<mlir::Value>{adaptor.getResults().begin(), adaptor.getResults().end()};
         });
         for (size_t i = 0; i < res.size(); i++) {
            auto convertedType = typeConverter->convertType(res[i].getType());
            if (res[i].getType() != convertedType) {
               res[i] = rewriter.create<mlir::UnrealizedConversionCastOp>(lookupOp->getLoc(), convertedType, res[i]).getResult(0);
            }
         }
         return res;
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
      auto valPtrType = valStorageHelper.getRefType();
      auto entryPtrType = util::RefType::get(context, entryType);
      auto htType = util::RefType::get(context, entryPtrType);

      Value castedState = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(getContext(), mlir::TupleType::get(getContext(), {htType, rewriter.getIndexType()})), adaptor.getState());
      Value ht = rewriter.create<util::LoadElementOp>(loc, htType, castedState, 0);
      Value htMask = rewriter.create<util::LoadElementOp>(loc, rewriter.getIndexType(), castedState, 1);

      Value trueValue = rewriter.create<arith::ConstantOp>(loc, rewriter.getIntegerAttr(rewriter.getI1Type(), 1));
      Value falseValue = rewriter.create<arith::ConstantOp>(loc, rewriter.getIntegerAttr(rewriter.getI1Type(), 0));

      //position = hash & hashTableMask
      Value position = rewriter.create<arith::AndIOp>(loc, htMask, hashed);
      // ptr = &hashtable[position]
      Type bucketPtrType = util::RefType::get(context, entryType);
      Value firstPtr = rewriter.create<util::LoadOp>(loc, bucketPtrType, ht, position);
      Value tagMatches = rewriter.create<util::PtrTagMatches>(loc, rewriter.getI1Type(), firstPtr, hashed);
      firstPtr = rewriter.create<arith::SelectOp>(loc, tagMatches, rewriter.create<util::UnTagPtr>(loc, firstPtr.getType(), firstPtr), rewriter.create<util::InvalidRefOp>(loc, firstPtr.getType()));

      auto whileOp = rewriter.create<scf::WhileOp>(loc, bucketPtrType, ValueRange({firstPtr}));
      Block* before = new Block;
      before->addArgument(bucketPtrType, loc);
      whileOp.getBefore().push_back(before);
      Block* after = new Block;
      after->addArgument(bucketPtrType, loc);
      whileOp.getAfter().push_back(after);

      rewriter.atStartOf(before, [&](SubOpRewriter& rewriter) {
         Value ptr = before->getArgument(0);

         Value currEntryPtr = ptr;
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
                        loc,  keyMatches, [&](OpBuilder& b, Location loc) {


                           b.create<scf::YieldOp>(loc, ValueRange{falseValue, ptr}); }, [&](OpBuilder& b, Location loc) {
                           //          ptr = &entry.next
                           Value newEntryPtr=b.create<util::LoadElementOp>(loc, i8PtrType, currEntryPtr, 0);
                           Value newPtr=b.create<util::GenericMemrefCastOp>(loc, bucketPtrType,newEntryPtr);
                           //          yield ptr,done=false
                           b.create<scf::YieldOp>(loc, ValueRange{trueValue, newPtr }); });
                     b.create<scf::YieldOp>(loc, ifOp2.getResults());
                  }, [&](OpBuilder& b, Location loc) {
                     //          ptr = &entry.next
                     Value newEntryPtr=b.create<util::LoadElementOp>(loc, i8PtrType, currEntryPtr, 0);
                     Value newPtr=b.create<util::GenericMemrefCastOp>(loc, bucketPtrType,newEntryPtr);
                     //          yield ptr,done=false
                     b.create<scf::YieldOp>(loc, ValueRange{trueValue, newPtr });});
               b.create<scf::YieldOp>(loc, ifOpH.getResults()); }, [&](OpBuilder& b, Location loc) {
               auto initialVals = initValBuilder(rewriter);
               //       %newEntry = ...
               Value entryRef=rt::Hashtable::insert(b,loc)({hashTable,hashed})[0];
               Value entryRefCasted= rewriter.create<util::GenericMemrefCastOp>(loc, bucketPtrType, entryRef);
               Value kvRef = rewriter.create<util::TupleElementPtrOp>(loc, kvPtrType, entryRefCasted, 2);
               Value keyRef = rewriter.create<util::TupleElementPtrOp>(loc, keyPtrType, kvRef, 0);
               Value valRef = rewriter.create<util::TupleElementPtrOp>(loc, valPtrType, kvRef, 1);
               keyStorageHelper.storeOrderedValues(keyRef,lookupKey,rewriter,loc);
               valStorageHelper.storeOrderedValues(valRef,initialVals,rewriter,loc);

               b.create<scf::YieldOp>(loc, ValueRange{falseValue, entryRefCasted}); });
         //       if(compare(entry.key,key)){

         Value done = ifOp.getResult(0);
         Value newPtr = ifOp.getResult(1);
         rewriter.create<scf::ConditionOp>(loc, done, ValueRange({newPtr}));
      });
      rewriter.atStartOf(after, [&](SubOpRewriter& rewriter) {
         rewriter.create<scf::YieldOp>(loc, after->getArguments());
      });
      Value currEntryPtr = whileOp.getResult(0);
      Value kvAddress = rewriter.create<util::TupleElementPtrOp>(loc, kvPtrType, currEntryPtr, 2);
      mapping.define(lookupOp.getRef(), rewriter.create<util::TupleElementPtrOp>(lookupOp->getLoc(), util::RefType::get(getContext(), kvType.getType(1)), kvAddress, 1));
      rewriter.replaceTupleStream(lookupOp, mapping);
   }
};

class HashMapRefGatherOpLowering : public SubOpTupleStreamConsumerConversionPattern<subop::GatherOp, 2> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::GatherOp, 2>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::GatherOp gatherOp) const override {
      auto refType = gatherOp.getRef().getColumn().type;
      auto referenceType = mlir::dyn_cast_or_null<subop::HashMapEntryRefType>(refType);
      if (!referenceType) { return failure(); }
      return success();
   }

   void rewrite(subop::GatherOp gatherOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto refType = gatherOp.getRef().getColumn().type;
      auto referenceType = mlir::cast<subop::HashMapEntryRefType>(refType);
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

class UnwrapOptionalHashmapRefLowering : public SubOpTupleStreamConsumerConversionPattern<subop::UnwrapOptionalRefOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::UnwrapOptionalRefOp>::SubOpTupleStreamConsumerConversionPattern;
   LogicalResult match(subop::UnwrapOptionalRefOp op) const override {
      auto optionalType = mlir::dyn_cast_or_null<subop::OptionalType>(op.getOptionalRef().getColumn().type);
      if (!optionalType) return failure();
      auto lookupRefType = mlir::dyn_cast_or_null<subop::LookupEntryRefType>(optionalType.getT());
      if (!lookupRefType) return failure();
      auto hashmapType = mlir::dyn_cast_or_null<subop::HashMapType>(lookupRefType.getState());
      if (!hashmapType) return failure();
      return success();
   }

   void rewrite(subop::UnwrapOptionalRefOp op, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto optionalType = mlir::cast<subop::OptionalType>(op.getOptionalRef().getColumn().type);
      auto lookupRefType = mlir::cast<subop::LookupEntryRefType>(optionalType.getT());
      auto hashmapType = mlir::cast<subop::HashMapType>(lookupRefType.getState());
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

void populateHashMapPatternsCPU(PatternRegistrar& patterns) {
   patterns.add<CreateHashMapLowering>();
   patterns.add<ScanHashMapLowering>();
   patterns.add<LookupHashMapLowering>();
   patterns.add<PureLookupHashMapLowering>();
   patterns.add<HashMapRefGatherOpLowering>();
   patterns.add<ScanHashMapListLowering>();
   patterns.add<MergeThreadLocalHashMap>();
   patterns.add<UnwrapOptionalHashmapRefLowering>();
}
void populateHashMapPatternsGPU(PatternRegistrar& patterns) {
   patterns.add<CreateHashMapLowering>();
   patterns.add<ScanHashMapLowering>();
   patterns.add<LookupHashMapLowering>();
   patterns.add<PureLookupHashMapLowering>();
   patterns.add<HashMapRefGatherOpLowering>();
   patterns.add<ScanHashMapListLowering>();
   patterns.add<MergeThreadLocalHashMap>();
   patterns.add<UnwrapOptionalHashmapRefLowering>();
}

} // namespace lingodb::compiler::subop_to_cf
