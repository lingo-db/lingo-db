// Open-addressing multimaps (GPU join hash tables): create, lookup, scan, gather, scatter.
#include "../Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

class ScanListOALowering : public SubOpConversionPattern<subop::ScanListOp> {
   public:
   using SubOpConversionPattern<subop::ScanListOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanListOp scanOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto listType = mlir::dyn_cast_or_null<subop::ListType>(scanOp.getList().getType());
      if (!listType) return mlir::failure();
      auto lookupRefType = mlir::dyn_cast_or_null<subop::LookupEntryRefType>(listType.getT());
      if (!lookupRefType) return mlir::failure();
      auto oaType = mlir::dyn_cast_or_null<subop::OAMultiMapType>(lookupRefType.getState());
      if (!oaType) return mlir::failure();
      EntryStorageHelper storageHelper = getOAMultiMapSlotStorage(scanOp, oaType, typeConverter);
      auto bucketRefType = storageHelper.getRefType();
      ColumnMapping mapping;
      auto loc = scanOp->getLoc();
      mlir::Block* keyEqBlock = rewriter.oaProbe.keyEq.lookup(scanOp.getList().getType());
      assert(keyEqBlock && "scan_list over an OA multimap list without a lowered lookup");
      llvm::SmallVector<mlir::Value> unpacked;
      rewriter.createOrFold<util::UnPackOp>(unpacked, loc, adaptor.getList());
      //ht, buckedPos, maxWalk,  packedKeys
      auto ht = unpacked[0];
      ht = rewriter.create<util::GenericMemrefCastOp>(loc, bucketRefType, ht);
      auto bucketPos = unpacked[1];
      auto htMask = unpacked[2];
      auto hash = unpacked[3];
      auto c1i32 = rewriter.create<arith::ConstantIntOp>(loc, 1, 32);
      hash = rewriter.create<arith::OrIOp>(loc, hash, c1i32);
      auto packedKeys = unpacked[4];
      auto bloomPass = unpacked[5]; // i1: false => key definitely absent => empty list (skip the walk)
      auto unpackedKeys = rewriter.create<util::UnPackOp>(loc, packedKeys);
      // ht stays the table base; the walk wraps modulo the table size: slot = (bucketPos + offset(i)) & htMask.
      // Probe scheme (LINGODB_OA_PROBE, default 1), must mirror buildOpenAddressing. 0=linear, 1=triangular, 2=double-hash.
      int oaProbe = getenv("LINGODB_OA_PROBE") ? atoi(getenv("LINGODB_OA_PROBE")) : 1;
      // Offsets computed in i64 (the i32 triangular i*(i+1) would overflow at i~46340, diverging from
      // the u64 build's probe sequence -> a hot key with that many duplicates could be mis-walked).
      auto i64t = rewriter.getI64Type();
      auto c1i64 = rewriter.create<arith::ConstantIntOp>(loc, 1, 64);
      // The slot the i-th probe of this key lands in. All three users (the walk's condition, its body
      // and the single-match walk) go through this, so they follow one probe sequence.
      auto slotPtrAt = [&](mlir::OpBuilder& b, mlir::Value i) -> mlir::Value {
         mlir::Value ii = b.create<arith::ExtUIOp>(loc, i64t, i);
         mlir::Value bp = b.create<arith::ExtUIOp>(loc, i64t, bucketPos);
         mlir::Value hm = b.create<arith::ExtUIOp>(loc, i64t, htMask);
         mlir::Value off = ii;
         if (oaProbe == 1) { // triangular: i*(i+1)/2
            auto ip1 = b.create<arith::AddIOp>(loc, ii, c1i64);
            auto prod = b.create<arith::MulIOp>(loc, ii, ip1);
            off = b.create<arith::ShRUIOp>(loc, prod, c1i64);
         } else if (oaProbe == 2) { // double-hash: i*((bucketPos*GOLDEN)|1)
            auto golden = b.create<arith::ConstantIntOp>(loc, (int64_t) 2654435761u, 64);
            auto mul = b.create<arith::MulIOp>(loc, bp, golden);
            auto step = b.create<arith::OrIOp>(loc, mul, c1i64);
            off = b.create<arith::MulIOp>(loc, ii, step);
         }
         mlir::Value pos = b.create<arith::AddIOp>(loc, bp, off);
         pos = b.create<arith::AndIOp>(loc, pos, hm);
         return b.create<util::ArrayElementPtrOp>(loc, bucketRefType, ht, b.create<arith::IndexCastOp>(loc, b.getIndexType(), pos));
      };

      mlir::Value c0 = rewriter.create<arith::ConstantIntOp>(loc, 0, 32);
      // Whether the i-th probed slot holds an entry (its stored hash is not 0); an empty slot ends the walk.
      auto slotOccupied = [&](mlir::OpBuilder& b, mlir::Value i) -> mlir::Value {
         mlir::Value slotPtr = slotPtrAt(b, i);
         mlir::Value hashPtr = b.create<util::GenericMemrefCastOp>(loc, util::RefType::get(b.getI32Type()), slotPtr);
         mlir::Value storedHash = b.create<util::LoadOp>(loc, hashPtr);
         return b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, storedHash, c0);
      };

      // For a `single_match` list (<=1 matching entry, e.g. a unique/build-key-unique join key) the
      // probe loop only needs to FIND the one entry. Carry a `found` flag, break the walk as soon as the
      // key matches, and emit the downstream pipeline ONCE in an `if (found)` AFTER the loop instead of
      // nested inside the collision-loop body -- so the heavy consumer (e.g. the aggregation in TPC-H
      // Q10 kernel_6) is straight-line control flow that runs exactly once, not inside the while. The
      // early break also skips the rest of the collision chain. (TPC-H SF10 GPU: -2.1% total exec,
      // wins up to -13% on dimension-join-heavy queries; q8 +3%.)
      if (scanOp->hasAttr("single_match")) {
         auto i1t = rewriter.getI1Type();
         mlir::Value falseV = rewriter.create<arith::ConstantIntOp>(loc, 0, 1);
         auto smWhile = rewriter.create<mlir::scf::WhileOp>(loc, mlir::TypeRange{rewriter.getI32Type(), i1t}, mlir::ValueRange{c0, falseV});
         Block* smBefore = new Block;
         Block* smAfter = new Block;
         smWhile.getBefore().push_back(smBefore);
         smWhile.getAfter().push_back(smAfter);
         mlir::Value bIdx = smBefore->addArgument(rewriter.getI32Type(), loc);
         mlir::Value bFound = smBefore->addArgument(i1t, loc);
         mlir::Value aIdx = smAfter->addArgument(rewriter.getI32Type(), loc);
         smAfter->addArgument(i1t, loc); // aFound (always false in the body; before stops once found)
         rewriter.atStartOf(smBefore, [&](SubOpRewriter& rewriter) {
            // occupied = bloomPass ? (hash@bIdx != 0) : false   (mirrors the default walk's condition)
            auto ifOp = rewriter.create<mlir::scf::IfOp>(loc, bloomPass, [&](mlir::OpBuilder& b, mlir::Location loc) {
                  mlir::Value hashEq = slotOccupied(b, bIdx);
                  b.create<mlir::scf::YieldOp>(loc, hashEq); }, [&](mlir::OpBuilder& b, mlir::Location loc) { b.create<mlir::scf::YieldOp>(loc, b.create<mlir::arith::ConstantIntOp>(loc, 0, 1).getResult()); });
            mlir::Value one1 = rewriter.create<arith::ConstantIntOp>(loc, 1, 1);
            mlir::Value notFound = rewriter.create<arith::XOrIOp>(loc, bFound, one1);
            mlir::Value cond = rewriter.create<arith::AndIOp>(loc, ifOp.getResult(0), notFound);
            rewriter.create<mlir::scf::ConditionOp>(loc, cond, mlir::ValueRange{bIdx, bFound});
         });
         rewriter.atStartOf(smAfter, [&](SubOpRewriter& rewriter) {
            auto bucketPtr = slotPtrAt(rewriter, aIdx);
            auto valueMap = storageHelper.getValueMap(bucketPtr, rewriter, loc);
            llvm::SmallVector<mlir::Value> arguments;
            for (auto kM : oaType.getKeyMembers().getMembers()) {
               arguments.push_back(valueMap.get(kM));
            }
            arguments.insert(arguments.end(), unpackedKeys.result_begin(), unpackedKeys.result_end());
            auto keysMatch = inlineBlock(keyEqBlock, rewriter, arguments)[0];
            mlir::Value nextI = rewriter.create<arith::AddIOp>(loc, aIdx, c1i32);
            mlir::Value nextIdx = rewriter.create<mlir::arith::SelectOp>(loc, keysMatch, aIdx, nextI);
            rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{nextIdx, keysMatch});
         });
         mlir::Value finalIdx = smWhile.getResult(0);
         mlir::Value finalFound = smWhile.getResult(1);
         rewriter.create<mlir::scf::IfOp>(loc, finalFound, [&](mlir::OpBuilder& b2, mlir::Location loc) {
            auto foundPtr = slotPtrAt(rewriter, finalIdx);
            mapping.define(scanOp.getElem(), foundPtr);
            rewriter.replaceTupleStream(scanOp, mapping);
            b2.create<mlir::scf::YieldOp>(loc);
         });
         return success();
      }
      auto whileOp = rewriter.create<mlir::scf::WhileOp>(loc, rewriter.getI32Type(), c0);
      Block* before = new Block;
      Block* after = new Block;
      whileOp.getBefore().push_back(before);
      whileOp.getAfter().push_back(after);
      mlir::Value currIdx = after->addArgument(rewriter.getI32Type(), loc);
      mlir::Value beforeCurrIdx = before->addArgument(rewriter.getI32Type(), loc);
      rewriter.atStartOf(after, [&](SubOpRewriter& rewriter) {
         auto bucketPtr = slotPtrAt(rewriter, currIdx);

         auto valueMap = storageHelper.getValueMap(bucketPtr, rewriter, loc);
         llvm::SmallVector<mlir::Value> arguments;
         for (auto kM : oaType.getKeyMembers().getMembers()) {
            arguments.push_back(valueMap.get(kM));
         }
         arguments.insert(arguments.end(), unpackedKeys.result_begin(), unpackedKeys.result_end());
         auto keysMatch = inlineBlock(keyEqBlock, rewriter, arguments)[0];
         rewriter.create<mlir::scf::IfOp>(
            loc, keysMatch, [&](mlir::OpBuilder& builder2, mlir::Location loc) {
               mapping.define(scanOp.getElem(), bucketPtr);
               rewriter.replaceTupleStream(scanOp, mapping);
               builder2.create<mlir::scf::YieldOp>(loc);
            });
         mlir::Value next = rewriter.create<arith::AddIOp>(loc, currIdx, c1i32);
         rewriter.create<mlir::scf::YieldOp>(loc, next);
      });
      rewriter.atStartOf(before, [&](SubOpRewriter& rewriter) {
         // Bloom prefilter: on a bloom-negative the key is definitely absent, so yield false
         // immediately (0 iterations = empty list) WITHOUT the random HT bucket load. Both branches
         // use the lambda's builder `b` so the ops land inside the if regions. Loop-invariant, so it
         // only costs one branch on the first iteration.
         auto ifOp = rewriter.create<mlir::scf::IfOp>(loc, bloomPass, [&](mlir::OpBuilder& b, mlir::Location loc) {
                     mlir::Value hashEq = slotOccupied(b, beforeCurrIdx);
                     b.create<mlir::scf::YieldOp>(loc, hashEq); }, [&](mlir::OpBuilder& b, mlir::Location loc) {
                     mlir::Value f = b.create<mlir::arith::ConstantIntOp>(loc, 0, 1);
                     b.create<mlir::scf::YieldOp>(loc, f); });
         rewriter.create<mlir::scf::ConditionOp>(loc, ifOp.getResult(0), beforeCurrIdx);
      });
      return success();
   }
};

mlir::Value castToOAMultiMapView(SubOpRewriter& rewriter, mlir::Location loc, mlir::Value state) {
   auto* context = rewriter.getContext();
   auto i32 = rewriter.getI32Type();
   auto i64 = rewriter.getI64Type();
   auto htType = util::RefType::get(context, rewriter.getPtrType());
   auto bloomType = util::RefType::get(context, i64);
   // {ht@0, htMask@8, maxWalk@12, htSize@16, bytes@24, bloom@32, bloomMask@40}
   auto viewType = mlir::TupleType::get(context, {htType, i32, i32, i64, i64, bloomType, i64});
   return rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(context, viewType), state);
}

mlir::Value buildOABloomTest(SubOpRewriter& rewriter, mlir::Location loc, mlir::Value view, mlir::Value hashIdx) {
   auto indexType = rewriter.getIndexType();
   auto i64Type = rewriter.getI64Type();
   auto bloomPtrType = util::RefType::get(rewriter.getContext(), i64Type);
   mlir::Value bloom = rewriter.create<util::LoadElementOp>(loc, bloomPtrType, view, OAMultiMapView::bloom);
   mlir::Value bloomMask = rewriter.create<util::LoadElementOp>(loc, i64Type, view, OAMultiMapView::bloomMask);
   // Guard on bloomMask != 0 so a disabled filter passes WITHOUT reading the (null) bloom -- a single
   // loop-uniform branch. Enabled, test the 2 bits this key's hash sets at build time (the mixing
   // constant and the bit layout MUST match the build).
   mlir::Value c0i64 = rewriter.create<arith::ConstantIntOp>(loc, 0, 64);
   mlir::Value bloomEnabled = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, bloomMask, c0i64);
   auto bloomIf = rewriter.create<mlir::scf::IfOp>(
      loc, bloomEnabled,
      [&](mlir::OpBuilder& b, mlir::Location loc) {
         mlir::Value hash64 = b.create<arith::IndexCastOp>(loc, i64Type, hashIdx);
         mlir::Value mixC = b.create<arith::ConstantIntOp>(loc, static_cast<int64_t>(0x9E3779B97F4A7C15ull), 64);
         mlir::Value mix = b.create<arith::MulIOp>(loc, hash64, mixC);
         mlir::Value c6 = b.create<arith::ConstantIntOp>(loc, 6, 64);
         mlir::Value c32 = b.create<arith::ConstantIntOp>(loc, 32, 64);
         mlir::Value c63 = b.create<arith::ConstantIntOp>(loc, 63, 64);
         mlir::Value c1i64 = b.create<arith::ConstantIntOp>(loc, 1, 64);
         mlir::Value c0 = b.create<arith::ConstantIntOp>(loc, 0, 64);
         auto testBit = [&](mlir::Value bitIdx) -> mlir::Value {
            bitIdx = b.create<arith::AndIOp>(loc, bitIdx, bloomMask);
            mlir::Value wordIdx = b.create<arith::ShRUIOp>(loc, bitIdx, c6);
            mlir::Value wordPtr = b.create<util::ArrayElementPtrOp>(loc, bloomPtrType, bloom, b.create<arith::IndexCastOp>(loc, indexType, wordIdx));
            mlir::Value word = b.create<util::LoadOp>(loc, wordPtr);
            mlir::Value bit = b.create<arith::AndIOp>(loc, bitIdx, c63);
            mlir::Value bitMask = b.create<arith::ShLIOp>(loc, c1i64, bit);
            mlir::Value masked = b.create<arith::AndIOp>(loc, word, bitMask);
            return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, masked, c0);
         };
         mlir::Value hit1 = testBit(mix);
         mlir::Value shifted = b.create<arith::ShRUIOp>(loc, mix, c32);
         mlir::Value hit2 = testBit(shifted);
         mlir::Value both = b.create<arith::AndIOp>(loc, hit1, hit2);
         b.create<mlir::scf::YieldOp>(loc, both);
      },
      [&](mlir::OpBuilder& b, mlir::Location loc) {
         mlir::Value pass = b.create<arith::ConstantIntOp>(loc, 1, 1);
         b.create<mlir::scf::YieldOp>(loc, pass);
      });
   return bloomIf.getResult(0);
}

namespace {
template <class Fn>
void createAtCreation(SubOpRewriter& rewriter, mlir::Value array, const Fn& fn) {
   if (auto* creationOp = array.getDefiningOp()) {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointAfter(creationOp);
      fn(rewriter);
   } else {
      fn(rewriter);
   }
}
} // namespace

class LookupOpenAddresingMultiMapLowering : public SubOpTupleStreamConsumerConversionPattern<subop::LookupOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::LookupOp>::SubOpTupleStreamConsumerConversionPattern;
   LogicalResult match(subop::LookupOp lookupOp) const override {
      if (!mlir::isa<subop::OAMultiMapType>(lookupOp.getState().getType())) return failure();
      return success();
   }

   void rewrite(subop::LookupOp lookupOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto loc = lookupOp->getLoc();
      auto keyValues = mapping.resolve(lookupOp, lookupOp.getKeys());

      auto* context = getContext();
      auto htType = util::RefType::get(context, rewriter.getPtrType());
      Value view = castToOAMultiMapView(rewriter, loc, adaptor.getState());
      Value ht = rewriter.create<util::LoadElementOp>(loc, htType, view, OAMultiMapView::ht);
      Value htMask = rewriter.create<util::LoadElementOp>(loc, rewriter.getI32Type(), view, OAMultiMapView::htMask);
      mlir::Value hashIdx = hashKeys(keyValues, rewriter, lookupOp->getLoc());
      mlir::Value hash = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), hashIdx);
      // Bloom prefilter (adaptive: the build disables it when the table is small enough to stay cached).
      mlir::Value bloomPass = buildOABloomTest(rewriter, loc, view, hashIdx);

      Value buckedPos = rewriter.create<arith::AndIOp>(loc, htMask, hash);
      auto packedKeys = rewriter.create<util::PackOp>(loc, keyValues);

      // Pass htMask (not the unused maxWalk) so the scan walk can wrap modulo the table size. bloomPass
      // rides along so ScanList can skip the bucket walk on a bloom-negative -- it must gate the WALK
      // (-> empty list), NOT the tuple: anti/outer/mark joins keep the tuple when the list is empty.
      Value matches = rewriter.create<util::PackOp>(loc, ValueRange{ht, buckedPos, htMask, hash, packedKeys, bloomPass});
      rewriter.oaProbe.keyEq[lookupOp.getRef().getColumn().type] = &lookupOp.getEqFn().front();
      mapping.define(lookupOp.getRef(), matches);
      rewriter.replaceTupleStream(lookupOp, mapping);
   }
};

class OpenAddresingMultiMaGatherLowering : public SubOpTupleStreamConsumerConversionPattern<subop::GatherOp, 2> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::GatherOp, 2>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::GatherOp gatherOp) const override {
      auto refType = gatherOp.getRef().getColumn().type;
      auto lookupEntryRefType = mlir::dyn_cast_or_null<subop::LookupEntryRefType>(refType);
      if (!lookupEntryRefType) { return failure(); }
      return mlir::isa<subop::OAMultiMapType>(lookupEntryRefType.getState()) ? success() : failure();
   }

   void rewrite(subop::GatherOp gatherOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto oaType = mlir::cast<subop::OAMultiMapType>(mlir::cast<subop::LookupEntryRefType>(gatherOp.getRef().getColumn().type).getState());
      EntryStorageHelper storageHelper = getOAMultiMapSlotStorage(gatherOp, oaType, typeConverter);
      storageHelper.loadIntoColumns(gatherOp.getMapping(), mapping, mapping.resolve(gatherOp, gatherOp.getRef()), rewriter, gatherOp->getLoc());
      rewriter.replaceTupleStream(gatherOp, mapping);
   }
};

// Scatter into an open-addressing multimap entry (a mark/semi/anti-join marker write-back). The
// generic ScatterOpLowering uses the lookup ref's getMembers() == valueMembers only, computing the
// flag's offset as 0 -- but an OA table slot is laid out [hash, keys, values] (the OA build copies
// the buffer entry verbatim). Writing flag at offset 0 clobbers the hash and never touches the real
// flag slot, so the read-back (which uses the full leading-index layout) always sees false. Mirror
// the OA gather's layout (all members + leading index/hash) so the flag lands at the correct offset.
class OpenAddresingMultiMapScatterLowering : public SubOpTupleStreamConsumerConversionPattern<subop::ScatterOp, 2> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::ScatterOp, 2>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::ScatterOp scatterOp) const override {
      auto lookupEntryRefType = mlir::dyn_cast_or_null<subop::LookupEntryRefType>(scatterOp.getRef().getColumn().type);
      if (!lookupEntryRefType) return failure();
      return mlir::isa<subop::OAMultiMapType>(lookupEntryRefType.getState()) ? success() : failure();
   }

   void rewrite(subop::ScatterOp scatterOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto oaType = mlir::cast<subop::OAMultiMapType>(mlir::cast<subop::LookupEntryRefType>(scatterOp.getRef().getColumn().type).getState());
      EntryStorageHelper storageHelper = getOAMultiMapSlotStorage(scatterOp, oaType, typeConverter);
      auto ref = mapping.resolve(scatterOp, scatterOp.getRef());
      auto values = storageHelper.getValueMap(ref, rewriter, scatterOp->getLoc());
      for (auto x : scatterOp.getMapping().getMapping()) {
         values.set(x.first, mapping.resolve(scatterOp, x.second));
      }
      values.store();
      rewriter.eraseOp(scatterOp);
   }
};

class CreateOpenAddressingMultiMap : public SubOpConversionPattern<subop::CreateOAMultiMap> {
   using SubOpConversionPattern<subop::CreateOAMultiMap>::SubOpConversionPattern;
   LogicalResult matchAndRewrite(subop::CreateOAMultiMap createOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto bufferType = mlir::dyn_cast<subop::BufferType>(createOp.getSource().getType());
      if (!bufferType) return failure();
      auto hashIsFirst = bufferType.getMembers().getMembers()[0] == createOp.getHashMember().getMember();
      if (!hashIsFirst) return failure();
      mlir::Value htView;
      if (createOp->getParentOfType<subop::ExecutionStepOp>().isOnGPU()) {
         // force_bloom is stamped (in SpecializeSubOp) when a selective filter_empty_list probes this map.
         mlir::Value forceBloom = rewriter.create<arith::ConstantIntOp>(createOp->getLoc(), createOp->hasAttr("force_bloom") ? 1 : 0, 32);
         htView = rt::DeviceMemoryFuncs::createOpenAddressingMultiMap(rewriter, createOp->getLoc())({adaptor.getSource(), forceBloom})[0];
      } else {
         htView = rt::OpenAddressingMultiMap::build(rewriter, createOp->getLoc())({adaptor.getSource()})[0];
      }
      rewriter.replaceOp(createOp, htView);
      return success();
   }
};

// Scan an open-addressing multimap's own entries (the copies in its hashtable, NOT the backing
// buffer). The OA build copies each buffer entry into a table slot, so writes made to an entry via
// a lookup ref (a mark/semi/anti-join marker scatter) land in the slot, not the buffer -- the
// marker read-back therefore has to scan the table. Hashes are well distributed, so we split the
// flat slot array statically across all threads (globalTID, stride numThreads); each thread tests
// its slot's stored hash (low 32 bits, nonzero iff occupied -- storedHash always has lsb set) and
// yields the occupied ones. Slot layout matches the buffer entry ([hash, keys, values]), so the
// existing OA gather (leading-index EntryStorageHelper) reads members straight from the slot ptr.
class ScanRefsOAMultiMapLoweringGPU : public SubOpConversionPattern<subop::ScanRefsOp> {
   public:
   using SubOpConversionPattern<subop::ScanRefsOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanRefsOp scanOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto oaType = mlir::dyn_cast_or_null<subop::OAMultiMapType>(scanOp.getState().getType());
      if (!oaType) return failure();
      auto loc = scanOp->getLoc();
      auto* ctxt = scanOp->getContext();
      auto i32 = rewriter.getI32Type();
      // Slot storage type = [hash(index), keys..., values...] (leading index member), matching the
      // buffer entry the OA build copied from and what the OA lookup/gather use.
      EntryStorageHelper storageHelper = getOAMultiMapSlotStorage(scanOp, oaType, typeConverter);
      auto bucketRefType = storageHelper.getRefType();

      auto emitSlotLoop = [&](SubOpRewriter& rewriter) {
         auto htPtrTy = util::RefType::get(ctxt, rewriter.getPtrType());
         mlir::Value statePtr = rewriter.getMapped(scanOp.getState());
         mlir::Value castedState = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(ctxt, mlir::TupleType::get(ctxt, {htPtrTy, i32, i32})), statePtr);
         mlir::Value ht = rewriter.create<util::LoadElementOp>(loc, htPtrTy, castedState, 0);
         mlir::Value htMask = rewriter.create<util::LoadElementOp>(loc, i32, castedState, 1);
         mlir::Value htCast = rewriter.create<util::GenericMemrefCastOp>(loc, bucketRefType, ht);
         mlir::Value c1I32 = rewriter.create<arith::ConstantIntOp>(loc, 1, 32);
         mlir::Value c0I32 = rewriter.create<arith::ConstantIntOp>(loc, 0, 32);
         mlir::Value tableSize = rewriter.create<arith::AddIOp>(loc, htMask, c1I32);
         mlir::Value tableSizeIdx = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), tableSize);
         auto [start, step] = getGPUScanStartStep(rewriter, loc, /*batchToGPU=*/true);
         mlir::Value startIdx = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), start);
         mlir::Value stepIdx = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), step);
         auto forOp = rewriter.create<mlir::scf::ForOp>(loc, startIdx, tableSizeIdx, stepIdx, mlir::ValueRange{});
         rewriter.atStartOf(forOp.getBody(), [&](SubOpRewriter& rewriter) {
            mlir::Value slotPtr = rewriter.create<util::ArrayElementPtrOp>(loc, bucketRefType, htCast, forOp.getInductionVar());
            mlir::Value hashPtr = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(ctxt, i32), slotPtr);
            mlir::Value hash = rewriter.create<util::LoadOp>(loc, hashPtr);
            mlir::Value occupied = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, hash, c0I32);
            auto ifOp = rewriter.create<mlir::scf::IfOp>(loc, occupied, /*withElseRegion=*/false);
            rewriter.atStartOf(ifOp.thenBlock(), [&](SubOpRewriter& rewriter) {
               ColumnMapping mapping;
               mapping.define(scanOp.getRef(), slotPtr);
               rewriter.replaceTupleStream(scanOp, mapping);
            });
         });
      };

      // Nested scan (kernel already built for this step): inline the slot loop directly.
      if (rewriter.isKernelFinalized()) {
         emitSlotLoop(rewriter);
         return success();
      }

      rewriter.inGPUKernelBody([&](SubOpRewriter& rewriter) {
         rewriter.loadGPUStepContext(loc, typeConverter);
         emitSlotLoop(rewriter);
      });
      rewriter.finalizeAndLaunchGPUKernel(loc);
      mlir::Value context = rewriter.storeGPUStepContext(loc);
      mlir::Value stream = rt::DeviceMemoryFuncs::getThreadStream(rewriter, loc)({})[0];
      // Auto-sized grid and block, clamped to the device caps the kernel-local slot arrays are sized for.
      mlir::Value grid = rewriter.create<arith::ConstantIntOp>(loc, -1, 32);
      mlir::Value block = rewriter.create<arith::ConstantIntOp>(loc, -1, 32);
      rewriter.callGPUStepWrapper(loc, context, grid, block, stream);
      return success();
   }
};

void populateOAMultiMapPatternsCPU(PatternRegistrar& patterns) {
   patterns.add<CreateOpenAddressingMultiMap>();
   patterns.add<ScanListOALowering>();
   patterns.add<LookupOpenAddresingMultiMapLowering>();
   patterns.add<OpenAddresingMultiMaGatherLowering>();
}
void populateOAMultiMapPatternsGPU(PatternRegistrar& patterns) {
   patterns.add<ScanRefsOAMultiMapLoweringGPU>(); // scan an OA multimap's own (scattered) entries -- mark/semi-join marker read-back
   patterns.add<CreateOpenAddressingMultiMap>();
   patterns.add<ScanListOALowering>();
   patterns.add<LookupOpenAddresingMultiMapLowering>();
   patterns.add<OpenAddresingMultiMaGatherLowering>();
   patterns.add<OpenAddresingMultiMapScatterLowering>(); // marker write-back at the correct slot offset
}

} // namespace lingodb::compiler::subop_to_cf
