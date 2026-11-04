// The lookup-or-insert into a pre-aggregation fragment: the group-by hot path. One pattern per
// target (LookupPreAggrHtFragmentCPU / ...GPU) over a shared description of the entry layout; the
// GPU one also writes the entry lock token that the reduce (ReduceLock.cpp) takes.
//
// On the GPU, the device runtime owns the dedup directory's and the entry locks' representation;
// this lowering reaches them only through device functions with one meaning:
//   - Dedup directory: PreAggregationHTFragCacheLoad / CachePublish (release) at a position.
//   - Lock token: an opaque i64 -- a directory position, or what PreAggregationHTFragScratchLock
//     returned -- that tryLockPreAggrHTEntry / unlockPreAggrHTEntry resolve (on cudaRT one bit of
//     a shared bitmap, or a scratch-slot word).
//   - Acquire points: PreAggregationHTFragCacheAcquire before a directory hit's key is read, and
//     PreAggregationHTFragScratchAcquire before a scratch slot another lane published is read
//     (a fence where the runtime's memory model needs one there, else a no-op).
//
// The GPU lookup resolves a row's entry through up to three tiers, each of which can be switched
// off for experiments (all on by default):
//   1. warp-local scratch (LINGODB_NO_SCRATCH_AGG): a per-warp, direct-mapped, never-evicted slot
//      per hot key, combined into under a warp-local lock; a row whose slot belongs to another key
//      falls through to
//   2. the block-shared dedup directory, probed through an inline hash hint
//      (LINGODB_NO_INLINE_HASH) before the entry itself is touched; a miss creates a new entry, and
//   3. warp-dedup (LINGODB_NO_WARP_DEDUP) makes the lanes of a warp that miss with the same key
//      create ONE entry instead of one each.
#include "../DeviceFunctions.h"
#include "../Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {
namespace {

bool scratchTierEnabled() {
   static const bool enabled = !getenv("LINGODB_NO_SCRATCH_AGG");
   return enabled;
}
bool inlineHashEnabled() {
   static const bool enabled = !getenv("LINGODB_NO_INLINE_HASH");
   return enabled;
}
bool warpDedupEnabled() {
   static const bool enabled = !getenv("LINGODB_NO_WARP_DEDUP");
   return enabled;
}

// The fragment a lookup-or-insert targets: the state itself, or what a kernel-local handle wraps.
subop::PreAggrHtFragmentType fragmentTypeOf(subop::LookupOrInsertOp lookupOp) {
   mlir::Type stateType = lookupOp.getState().getType();
   if (auto kernelLocalType = mlir::dyn_cast_or_null<subop::KernelLocalType>(stateType)) {
      stateType = kernelLocalType.getWrapped();
   }
   return mlir::dyn_cast_or_null<subop::PreAggrHtFragmentType>(stateType);
}

// What the CPU and the GPU lowering of one lookup-or-insert share: the entry layout
// {next, hash, {keys, values}}, the lookup key and its hash, and the op's eq and init regions.
class FragmentLookup {
   protected:
   subop::LookupOrInsertOp lookupOp;
   mlir::Value state; // the lowered fragment
   SubOpRewriter& rewriter;
   mlir::TypeConverter* typeConverter;
   mlir::Location loc;
   subop::PreAggrHtFragmentType fragmentType;
   EntryStorageHelper keyStorageHelper;
   EntryStorageHelper valStorageHelper;
   llvm::SmallVector<mlir::Value> lookupKey;
   mlir::Value hashed; // index
   mlir::Type idxType;
   mlir::Type bucketPtrType; // ref to an entry
   mlir::Type kvPtrType, keyPtrType, valPtrType; // refs to an entry's {keys, values}, keys, values
   mlir::Type valueRefType; // the ref the lookup produces: an entry's values

   FragmentLookup(subop::LookupOrInsertOp lookupOp, mlir::Value state, SubOpRewriter& rewriter, ColumnMapping& mapping, mlir::TypeConverter* typeConverter)
      : lookupOp(lookupOp), state(state), rewriter(rewriter), typeConverter(typeConverter), loc(lookupOp->getLoc()), fragmentType(fragmentTypeOf(lookupOp)),
        keyStorageHelper(lookupOp, fragmentType.getKeyMembers(), false, typeConverter),
        valStorageHelper(lookupOp, fragmentType.getValueMembers(), fragmentType.hasLock(), typeConverter) {
      lookupKey = mapping.resolve(lookupOp, lookupOp.getKeys());
      hashed = hashKeys(lookupKey, rewriter, loc);
      auto* context = rewriter.getContext();
      auto kvType = getHtKVType(fragmentType, *typeConverter);
      idxType = rewriter.getIndexType();
      bucketPtrType = util::RefType::get(context, getHtEntryType(fragmentType, *typeConverter));
      kvPtrType = util::RefType::get(context, kvType);
      keyPtrType = keyStorageHelper.getRefType();
      valPtrType = valStorageHelper.getRefType();
      valueRefType = util::RefType::get(context, kvType.getType(1));
   }

   // The aggregates' initial values (the op's init region), at the rewriter's insertion point.
   // Inlining consumes the region, so this can be called only once per lookup.
   llvm::SmallVector<mlir::Value> inlineInitValues() {
      llvm::SmallVector<mlir::Value> initVals;
      rewriter.inlineBlock<tuples::ReturnOpAdaptor>(&lookupOp.getInitFn().front(), {}, [&](tuples::ReturnOpAdaptor adaptor) {
         initVals = llvm::SmallVector<mlir::Value>{adaptor.getResults().begin(), adaptor.getResults().end()};
      });
      for (size_t i = 0; i < initVals.size(); i++) {
         auto convertedType = typeConverter->convertType(initVals[i].getType());
         if (initVals[i].getType() != convertedType) {
            initVals[i] = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, convertedType, initVals[i]).getResult(0);
         }
      }
      return initVals;
   }

   // i1: whether the key stored at `keyRef` equals the lookup key (the op's eq region).
   Value buildKeyMatchesAt(mlir::OpBuilder& b, Value keyRef) {
      auto entryKey = keyStorageHelper.getValueMap(keyRef, rewriter, loc);
      llvm::SmallVector<mlir::Value> arguments;
      arguments.insert(arguments.end(), entryKey.begin(), entryKey.end());
      arguments.insert(arguments.end(), lookupKey.begin(), lookupKey.end());
      return inlineBlock(&lookupOp.getEqFn().front(), b, arguments)[0];
   }
   // i1: whether the entry holds the lookup key.
   Value buildKeyMatches(mlir::OpBuilder& b, Value entryPtr) {
      Value kvAddress = rewriter.create<util::TupleElementPtrOp>(loc, kvPtrType, entryPtr, 2);
      Value keyRef = rewriter.create<util::TupleElementPtrOp>(loc, keyPtrType, kvAddress, 0);
      return buildKeyMatchesAt(b, keyRef);
   }
   // i1: whether the entry holds the lookup key, comparing the entry's stored hash first.
   Value buildHashAndKeyMatch(mlir::OpBuilder& b, Value entryPtr, Value falseValue) {
      Value entryHash = rewriter.create<util::LoadElementOp>(loc, idxType, entryPtr, 1);
      Value hashMatches = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, entryHash, hashed);
      auto ifOp = b.create<scf::IfOp>(
         loc, hashMatches,
         [&](OpBuilder& b, Location loc) {
            Value keyMatches = buildKeyMatches(b, entryPtr);
            b.create<scf::YieldOp>(loc, mlir::ValueRange{keyMatches});
         },
         [&](OpBuilder& b, Location loc) { b.create<scf::YieldOp>(loc, falseValue); });
      return ifOp.getResult(0);
   }
   // The ref the lookup produces for an entry: its values.
   Value valueRefOf(Value entryPtr) {
      Value kvAddress = rewriter.create<util::TupleElementPtrOp>(loc, kvPtrType, entryPtr, 2);
      return rewriter.create<util::TupleElementPtrOp>(loc, valueRefType, kvAddress, 1);
   }
};

// CPU: the fragment (runtime/PreAggregationHashtable.h) starts with its directory, an inline
// `Entry* ht[1024]` indexed with the hash bits above its 64 partitions, so the state pointer is the
// directory base. A miss inserts through the runtime and overwrites the directory slot.
class HostFragmentLookup : public FragmentLookup {
   static constexpr int64_t directorySlots = 1024;
   static constexpr int64_t partitionShift = 6;

   public:
   HostFragmentLookup(subop::LookupOrInsertOp lookupOp, mlir::Value state, SubOpRewriter& rewriter, ColumnMapping& mapping, mlir::TypeConverter* typeConverter)
      : FragmentLookup(lookupOp, state, rewriter, mapping, typeConverter) {}

   // The values of the lookup key's entry.
   Value resolve() {
      Value ht = state; // the directory base
      Value htMask = rewriter.create<arith::ConstantIndexOp>(loc, directorySlots - 1);
      Value falseValue = rewriter.create<arith::ConstantOp>(loc, rewriter.getIntegerAttr(rewriter.getI1Type(), 0));
      Value position = rewriter.create<arith::AndIOp>(loc, htMask, rewriter.create<arith::ShRUIOp>(loc, hashed, rewriter.create<mlir::arith::ConstantIndexOp>(loc, partitionShift)));
      Value currEntryPtr = rewriter.create<util::LoadOp>(loc, bucketPtrType, ht, position);
      Value occupied = rewriter.create<util::IsRefValidOp>(loc, rewriter.getI1Type(), currEntryPtr);
      auto hitIf = rewriter.create<scf::IfOp>(
         loc, occupied,
         [&](OpBuilder& b, Location loc) {
            Value matches = buildHashAndKeyMatch(b, currEntryPtr, falseValue);
            b.create<scf::YieldOp>(loc, matches);
         },
         [&](OpBuilder& b, Location loc) { b.create<scf::YieldOp>(loc, ValueRange{falseValue}); });
      auto entryIf = rewriter.create<scf::IfOp>(
         loc, hitIf.getResults()[0],
         [&](OpBuilder& b, Location loc) { b.create<scf::YieldOp>(loc, currEntryPtr); },
         [&](OpBuilder& b, Location loc) {
            // Built on a miss only: an init value can be a nested state (a window's buffer per group).
            auto initVals = inlineInitValues();
            Value entryRef = rt::PreAggregationHashtableFragment::insert(b, loc)({state, hashed})[0];
            Value entryRefCasted = rewriter.create<util::GenericMemrefCastOp>(loc, bucketPtrType, entryRef);
            Value kvRef = rewriter.create<util::TupleElementPtrOp>(loc, kvPtrType, entryRefCasted, 2);
            Value keyRef = rewriter.create<util::TupleElementPtrOp>(loc, keyPtrType, kvRef, 0);
            Value valRef = rewriter.create<util::TupleElementPtrOp>(loc, valPtrType, kvRef, 1);
            keyStorageHelper.storeOrderedValues(keyRef, lookupKey, rewriter, loc);
            valStorageHelper.storeOrderedValues(valRef, initVals, rewriter, loc);
            if (fragmentType.hasLock()) {
               auto lockPtr = valStorageHelper.getLockPointer(valRef, rewriter, loc);
               rt::EntryLock::initialize(rewriter, loc)({lockPtr});
            }
            b.create<scf::YieldOp>(loc, ValueRange{entryRefCasted});
         });
      return valueRefOf(entryIf.getResult(0));
   }
};

// GPU: see the top of this file for the tiers.
class DeviceFragmentLookup : public FragmentLookup {
   // Inside a nested_map body the per-tuple pipeline is DIVERGENT (each lane runs its own group's
   // loop), so warp-collective machinery (insertWarp, the warp-scratch tier, and warp-dedup unless
   // the target's collectives are divergence-safe) must be avoided: collective sync ops would wait
   // for lanes that are at different iterations (hang, TPC-DS q51). The non-collective, lock-free
   // single insert is used there instead.
   const bool divergentContext;
   // Window operator: a value member is a per-group state (a GrowingBuffer per partition).
   bool hasNestedStateMember = false;
   bool useScratchTier;
   bool useWarpDedup;
   Value stateAsI8Ptr;
   mlir::func::FuncOp insertDeviceFunc;
   mlir::func::FuncOp cacheHashLoadFn, cacheHashStoreFn; // inline-hash directory
   // The directory position of the lookup key: cache load/publish argument and lock token.
   Value positionI64;
   // The aggregates' identity values. Computed ONCE before the probe: the values are cheap constants
   // that every new-entry site (the tiers) can reuse.
   llvm::SmallVector<mlir::Value> hoistedInitVals;

   // Per-group nested-state members must be constructed once PER INSERTED GROUP -- the hoisted
   // init value would make every group of a thread share one buffer. The hoisted create is dropped
   // and a fresh device-side construction emitted at each new-entry site instead.
   struct PerMissBufferInit {
      size_t valueIdx;
      int64_t initialCapacity;
      mlir::Type storageType;
   };
   llvm::SmallVector<PerMissBufferInit> perMissBufferInits;

   public:
   // What a lookup resolves to: the entry's values, and the token of the lock that guards combining
   // into them (an opaque i64, see the top of this file).
   struct ResolvedEntry {
      mlir::Value valueRef;
      mlir::Value lockToken;
   };

   DeviceFragmentLookup(subop::LookupOrInsertOp lookupOp, mlir::Value state, SubOpRewriter& rewriter, ColumnMapping& mapping, mlir::TypeConverter* typeConverter)
      : FragmentLookup(lookupOp, state, rewriter, mapping, typeConverter), divergentContext(rewriter.inNestedMapBody) {
      insertDeviceFunc = (divergentContext ? deviceFns(rewriter).PreAggregationHTFragInsertSingle() : deviceFns(rewriter).PreAggregationHTFragInsertWarp());
      cacheHashLoadFn = deviceFns(rewriter).PreAggregationHTFragCacheHashLoad();
      cacheHashStoreFn = deviceFns(rewriter).PreAggregationHTFragCacheHashStore();
      stateAsI8Ptr = rewriter.create<util::GenericMemrefCastOp>(loc, rewriter.getI8PtrType(), state);
      for (auto m : fragmentType.getValueMembers().getMembers()) {
         hasNestedStateMember |= mlir::isa<subop::State>(m.internal->type);
      }
      // No scratch tier for
      //  - a lockable map, the GroupJoin build side: its key is duplicate-free (one insert per key,
      //    no contention), so the tier gives no benefit, and skipping it keeps every entry on the
      //    shared-insert path, the one that zero-initializes the per-entry lock word;
      //  - nested-state members: the tier would combine buffer POINTERS;
      //  - a divergent context (it is warp-collective).
      useScratchTier = scratchTierEnabled() && !fragmentType.hasLock() && !hasNestedStateMember && !divergentContext;
      // Warp-dedup: not for lockable maps either (unique keys: every lane would be its own leader).
      useWarpDedup = warpDedupEnabled() && !fragmentType.hasLock() && (!divergentContext || kGpuWarpCollectivesDivergenceSafe);
      hoistedInitVals = inlineInitValues();
      if (hasNestedStateMember) collectPerMissBufferInits();
   }

   ResolvedEntry resolve() {
      return useScratchTier ? resolveScratchFirst() : resolveShared();
   }

   private:
   void collectPerMissBufferInits() {
      auto valueMembers = fragmentType.getValueMembers().getMembers();
      for (size_t i = 0; i < valueMembers.size() && i < hoistedInitVals.size(); i++) {
         auto nestedBufferType = mlir::dyn_cast<subop::BufferType>(valueMembers[i].internal->type);
         if (!nestedBufferType) continue;
         mlir::Value v = hoistedInitVals[i];
         auto castOp = v.getDefiningOp<mlir::UnrealizedConversionCastOp>();
         if (castOp) v = castOp.getOperand(0);
         auto hoistedCreate = v.getDefiningOp<subop::GenericCreateOp>();
         if (!hoistedCreate) continue;
         int64_t cap = hoistedCreate->hasAttr("initial_capacity") ? mlir::cast<mlir::IntegerAttr>(hoistedCreate->getAttr("initial_capacity")).getInt() : kDefaultBufferCapacity;
         EntryStorageHelper nestedHelper(lookupOp, nestedBufferType.getMembers(), nestedBufferType.hasLock(), typeConverter);
         perMissBufferInits.push_back({i, cap, nestedHelper.getStorageType()});
         if (castOp) rewriter.eraseOp(castOp);
         rewriter.eraseOp(hoistedCreate);
      }
   }
   // The initial values of a new entry: the hoisted identities, with a fresh buffer per nested state.
   llvm::SmallVector<mlir::Value> materializeInitVals() {
      auto vals = hoistedInitVals;
      for (auto& init : perMissBufferInits) {
         auto createFn = deviceFns(rewriter).GrowingBufferCreate();
         mlir::Value cap = rewriter.create<mlir::arith::ConstantIntOp>(loc, init.initialCapacity, 32);
         mlir::Value ts = rewriter.create<util::SizeOfOp>(loc, rewriter.getIndexType(), init.storageType);
         mlir::Value tsI32 = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getI32Type(), ts);
         vals[init.valueIdx] = rewriter.create<mlir::func::CallOp>(loc, createFn, mlir::ValueRange{cap, tsI32}).getResult(0);
      }
      return vals;
   }

   // Materialize a brand-new entry: warp-coalesced insert, store key + identity value, [init the
   // entry lock], then publish the directory slot (inline-hash hint, release-fenced pointer swap).
   // Returns the entry as an i8*. Used by the leader and by hash-collision fallbacks of the
   // warp-dedup path, and as the sole call without warp-dedup.
   Value materializeNewEntry() {
      Value hashedAsI64 = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getI64Type(), hashed);
      Value entryRef = rewriter.create<mlir::func::CallOp>(loc, insertDeviceFunc, mlir::ValueRange{stateAsI8Ptr, hashedAsI64}).getResult(0);
      Value entryRefCasted = rewriter.create<util::GenericMemrefCastOp>(loc, bucketPtrType, entryRef);
      Value kvRef = rewriter.create<util::TupleElementPtrOp>(loc, kvPtrType, entryRefCasted, 2);
      Value keyRef = rewriter.create<util::TupleElementPtrOp>(loc, keyPtrType, kvRef, 0);
      Value valRef = rewriter.create<util::TupleElementPtrOp>(loc, valPtrType, kvRef, 1);
      keyStorageHelper.storeOrderedValues(keyRef, lookupKey, rewriter, loc);
      valStorageHelper.storeOrderedValues(valRef, materializeInitVals(), rewriter, loc);
      if (fragmentType.hasLock()) {
         // A GPU lockable fragment's per-entry lock word is part of the value storage and managed
         // entirely by generated code.
         auto lockPtr = valStorageHelper.getLockPointer(valRef, rewriter, loc);
         auto initFn = deviceFns(rewriter).initEntryLock();
         auto lockPtrI8 = rewriter.create<util::GenericMemrefCastOp>(loc, rewriter.getI8PtrType(), lockPtr);
         rewriter.create<mlir::func::CallOp>(loc, initFn, mlir::ValueRange{lockPtrI8});
      }
      // The directory is shared across the thread block, so an update must only become visible when
      // the future pointee has been fully initialized. Publish the inline hash hint FIRST:
      // CachePublish releases before it publishes the entry, so a reader that observes the new
      // entry also observes the hash.
      if (inlineHashEnabled()) {
         Value hashedI64 = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getI64Type(), hashed);
         rewriter.create<mlir::func::CallOp>(loc, cacheHashStoreFn, mlir::ValueRange{stateAsI8Ptr, positionI64, hashedI64});
      }
      Value entryRefAsI8 = rewriter.create<util::GenericMemrefCastOp>(loc, rewriter.getI8PtrType(), entryRef);
      rewriter.create<mlir::func::CallOp>(loc, deviceFns(rewriter).PreAggregationHTFragCachePublish(), mlir::ValueRange{stateAsI8Ptr, positionI64, entryRefAsI8});
      return entryRef;
   }

   // Warp-dedup of new entries: among the warp lanes that missed here, group by FULL hash (single
   // mask, reused for leader election + broadcast -- same discipline as warpAggGroupMask). The
   // group leader creates ONE entry and stores its key; the others receive the leader's entry
   // pointer and key-verify (hash==hash does NOT imply key==key) -- match => share it, mismatch
   // (rare collision) => create their own entry. Cuts the partial-entry count the FRAGTOHT merge
   // must dedup. Returns the lane's entry.
   Value materializeWarpDedupedEntry() {
      auto i64Ty = rewriter.getI64Type();
      // Lane masks are 64-bit on gfx90a (wave64): match the device _mlir_ciface_warp* signatures
      // (i64 mask in/out).
      auto groupMaskFn = deviceFns(rewriter).warpAggGroupMask();
      auto isLeaderFn = deviceFns(rewriter).warpIsLeaderMask();
      auto broadcastPtrFn = deviceFns(rewriter).warpBroadcastPtrMask();
      auto fenceFn = deviceFns(rewriter).threadfenceBlock();
      Value zero32 = rewriter.create<arith::ConstantIntOp>(loc, 0, 32);
      Value hashedI64 = rewriter.create<mlir::arith::IndexCastUIOp>(loc, i64Ty, hashed);
      Value mask = rewriter.create<mlir::func::CallOp>(loc, groupMaskFn, mlir::ValueRange{hashedI64}).getResult(0);
      Value isLeaderI = rewriter.create<mlir::func::CallOp>(loc, isLeaderFn, mlir::ValueRange{mask}).getResult(0);
      Value isLeader = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, isLeaderI, zero32);
      // leader: materialize (CachePublish releases the entry);
      // non-leader: yield a dummy valid i8* (ignored by the shfl, which reads only the leader).
      auto leaderIf = rewriter.create<scf::IfOp>(
         loc, isLeader,
         [&](OpBuilder& b2, Location l2) {
            Value e = materializeNewEntry();
            b2.create<scf::YieldOp>(l2, e);
         },
         [&](OpBuilder& b2, Location l2) { b2.create<scf::YieldOp>(l2, stateAsI8Ptr); });
      Value sharedI8 = rewriter.create<mlir::func::CallOp>(loc, broadcastPtrFn, mlir::ValueRange{mask, leaderIf.getResult(0)}).getResult(0);
      // Acquire, pairing CachePublish's release: followers received the pointer through the
      // broadcast, not through a synchronized read of the publish, so they need this before
      // touching the entry's key/value.
      rewriter.create<mlir::func::CallOp>(loc, fenceFn, mlir::ValueRange{});
      Value sharedEntry = rewriter.create<util::GenericMemrefCastOp>(loc, bucketPtrType, sharedI8);
      // The leader trivially owns the entry it just created, so it skips the key read+eq entirely
      // (broadcast returned its own pointer). ONLY non-leaders key-verify the shared entry: match =>
      // share, mismatch (rare collision) => own entry. Gating the verify on !isLeader keeps the
      // no-repetition case (every lane its own leader, e.g. distinct-key group-bys) at ~zero added
      // cost.
      auto finalIf = rewriter.create<scf::IfOp>(
         loc, isLeader,
         [&](OpBuilder& b2, Location l2) { b2.create<scf::YieldOp>(l2, sharedEntry); },
         [&](OpBuilder& b2, Location l2) {
            Value keyMatches = buildKeyMatches(b2, sharedEntry);
            auto useIf = rewriter.create<scf::IfOp>(
               loc, keyMatches,
               [&](OpBuilder& b3, Location l3) { b3.create<scf::YieldOp>(l3, sharedEntry); },
               [&](OpBuilder& b3, Location l3) {
                  Value own = materializeNewEntry();
                  Value ownCasted = rewriter.create<util::GenericMemrefCastOp>(loc, bucketPtrType, own);
                  b3.create<scf::YieldOp>(l3, ownCasted);
               });
            b2.create<scf::YieldOp>(l2, useIf.getResult(0));
         });
      return finalIf.getResult(0);
   }

   // The shared tier: probe the block-shared dedup directory, create the entry on a miss. The lock
   // token of the entry is its directory position: the runtime keeps one lock per position (on
   // cudaRT one bit of a per-block shared-memory bitmap) instead of the global entry's own lock,
   // which other kernels (merges) keep using. Rare collisions between different entries at one
   // position just serialize two groups.
   ResolvedEntry resolveShared() {
      Value htMask = rewriter.create<arith::ConstantIndexOp>(loc, gpuPreAggrCacheSlots() - 1);
      Value falseValue = rewriter.create<arith::ConstantOp>(loc, rewriter.getIntegerAttr(rewriter.getI1Type(), 0));
      // outputShift, NOT partitionShift: the block-local dedup directory must index off the same
      // hash bits regardless of the PHYSICAL partition count. Indexing off partitionShift made the
      // directory (and the warp scratch) re-hash whenever that count changed, collapsing
      // pre-aggregation for low-cardinality group-bys (aggregation g06: 64 groups -> 4.6x more
      // entries spilled; one merge block then held 79% of them and ran 2300x the median block).
      Value position = rewriter.create<arith::AndIOp>(loc, htMask, rewriter.create<arith::ShRUIOp>(loc, hashed, rewriter.create<mlir::arith::ConstantIndexOp>(loc, gpuRT::PreAggregationHashtableFragment::outputShift)));
      positionI64 = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getI64Type(), position);
      Value cachedEntry = rewriter.create<mlir::func::CallOp>(loc, deviceFns(rewriter).PreAggregationHTFragCacheLoad(), mlir::ValueRange{stateAsI8Ptr, positionI64}).getResult(0);
      Value currEntryPtr = rewriter.create<util::GenericMemrefCastOp>(loc, bucketPtrType, cachedEntry);
      Value candidate;
      if (inlineHashEnabled()) {
         // Inline-hash directory fast path: load the cached hash from SHARED memory and gate the
         // (scattered, global) entry access on a hash-hint match. This removes the occupant
         // `entry->hashValue` global load on the common high-cardinality MISS (the long_scoreboard
         // bottleneck). No acquire fence here: the cached hash is only a hint -- a false positive
         // costs an extra key compare, a stale/missed hint a benign duplicate insert. The acquire
         // fence is issued inside the hit branch, before the key is read.
         Value hashedI64 = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getI64Type(), hashed);
         Value cachedHash = rewriter.create<mlir::func::CallOp>(loc, cacheHashLoadFn, mlir::ValueRange{stateAsI8Ptr, positionI64}).getResult(0);
         Value hashHint = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, cachedHash, hashedI64);
         Value validPtr = rewriter.create<util::IsRefValidOp>(loc, rewriter.getI1Type(), currEntryPtr);
         candidate = rewriter.create<arith::AndIOp>(loc, validPtr, hashHint);
      } else {
         // Baseline (inline-hash off): unconditional acquire, then probe the entry.
         rewriter.create<mlir::func::CallOp>(loc, deviceFns(rewriter).PreAggregationHTFragCacheAcquire(), mlir::ValueRange{});
         candidate = rewriter.create<util::IsRefValidOp>(loc, rewriter.getI1Type(), currEntryPtr);
      }
      auto hitIf = rewriter.create<scf::IfOp>(
         loc, candidate,
         [&](OpBuilder& b, Location loc) {
            if (inlineHashEnabled()) {
               // Hash already matched in shared; acquire, then compare the key directly.
               rewriter.create<mlir::func::CallOp>(loc, deviceFns(rewriter).PreAggregationHTFragCacheAcquire(), mlir::ValueRange{});
               Value keyMatches = buildKeyMatches(b, currEntryPtr);
               b.create<scf::YieldOp>(loc, mlir::ValueRange{keyMatches});
            } else {
               Value matches = buildHashAndKeyMatch(b, currEntryPtr, falseValue);
               b.create<scf::YieldOp>(loc, matches);
            }
         },
         [&](OpBuilder& b, Location loc) { b.create<scf::YieldOp>(loc, ValueRange{falseValue}); });
      auto entryIf = rewriter.create<scf::IfOp>(
         loc, hitIf.getResults()[0],
         [&](OpBuilder& b, Location loc) { b.create<scf::YieldOp>(loc, currEntryPtr); },
         [&](OpBuilder& b, Location loc) {
            if (useWarpDedup) {
               Value entry = materializeWarpDedupedEntry();
               b.create<scf::YieldOp>(loc, ValueRange{entry});
            } else {
               Value entryRef = materializeNewEntry();
               Value entryRefCasted = rewriter.create<util::GenericMemrefCastOp>(loc, bucketPtrType, entryRef);
               b.create<scf::YieldOp>(loc, ValueRange{entryRefCasted});
            }
         });
      return ResolvedEntry{valueRefOf(entryIf.getResult(0)), positionI64};
   }

   // The warp-local scratch tier in front of the shared tier. Each warp owns direct-mapped slots;
   // a row whose key owns its slot combines into the slot under a warp-local per-slot lock (taken
   // in the reduce) and skips the shared-entry resolution entirely. Only the match_any group leader
   // probes/claims the slot (an empty slot is claimed, sticky, never evicted); its "is this slot
   // mine?" decision is broadcast to the group. A slot owned by another key sends the row to the
   // shared tier. So each warp contributes a bounded number of sticky scratch entries, which avoids
   // the eviction churn and merge inflation that hurt high-cardinality group-bys, and the slots,
   // ~32x smaller in total than per-thread ones, stay L1-resident.
   ResolvedEntry resolveScratchFirst() {
      auto* context = rewriter.getContext();
      auto scratchSlotFn = deviceFns(rewriter).PreAggregationHTFragScratchSlot();
      auto i8PtrType = rewriter.getI8PtrType();
      Value zero32 = rewriter.create<arith::ConstantIntOp>(loc, 0, 32);
      Value one32 = rewriter.create<arith::ConstantIntOp>(loc, 1, 32);
      Value hashedI64 = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getI64Type(), hashed);
      auto scratchLockFn = deviceFns(rewriter).PreAggregationHTFragScratchLock();
      // Single match_any group mask, computed ONCE and reused for both leader election and the
      // broadcast (see warpAggGroupMask in RTDeviceFuncsIface.cu: recomputing __activemask() per
      // call is UB across the divergent claim and mis-combines under join-driven lane patterns).
      // i64 lane masks (wave64) to match the device _mlir_ciface_warp* signatures.
      auto groupMaskFn = deviceFns(rewriter).warpAggGroupMask();
      auto isLeaderFn = deviceFns(rewriter).warpIsLeaderMask();
      auto broadcastFn = deviceFns(rewriter).warpBroadcastMask();
      auto fenceFn = deviceFns(rewriter).threadfenceBlock();
      auto tryClaimFn = deviceFns(rewriter).tryClaimScratchSlot();
      auto scratchAcquireFn = deviceFns(rewriter).PreAggregationHTFragScratchAcquire();

      Value slotI8 = rewriter.create<mlir::func::CallOp>(loc, scratchSlotFn, ValueRange{stateAsI8Ptr, hashedI64}).getResult(0);
      Value slotPtr = rewriter.create<util::GenericMemrefCastOp>(loc, bucketPtrType, slotI8);
      Value scratchLock = rewriter.create<mlir::func::CallOp>(loc, scratchLockFn, ValueRange{stateAsI8Ptr, hashedI64}).getResult(0);
      Value scratchKvA = rewriter.create<util::TupleElementPtrOp>(loc, kvPtrType, slotPtr, 2);
      Value scratchValRef = rewriter.create<util::TupleElementPtrOp>(loc, valueRefType, scratchKvA, 1);
      // Null when the fragment has no scratch (a runtime may leave it null, e.g. when its scratch
      // allocation fails); the slot/lock accessors then return null / an invalid token. Uniform per
      // fragment, so guarding the divergent probe/verify sites with it introduces no
      // warp-collective hazard; every lane just falls through to resolveShared (isMine stays 0).
      Value scratchOk = rewriter.create<util::IsRefValidOp>(loc, rewriter.getI1Type(), slotI8);

      // leader-only: probe/claim the warp-shared slot, yield isMine (1) / not (0) as i32.
      Value groupMask = rewriter.create<mlir::func::CallOp>(loc, groupMaskFn, ValueRange{hashedI64}).getResult(0);
      Value isLeader = rewriter.create<mlir::func::CallOp>(loc, isLeaderFn, ValueRange{groupMask}).getResult(0);
      Value isLeaderB = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, isLeader, zero32);
      Value probeScratch = rewriter.create<arith::AndIOp>(loc, isLeaderB, scratchOk);
      auto leaderIf = rewriter.create<scf::IfOp>(
         loc, probeScratch,
         [&](OpBuilder& b, Location l) {
            Value nextPtr = rewriter.create<util::LoadElementOp>(loc, i8PtrType, slotPtr, 0);
            // Acquire: pairs with the winning claimant's release (below) so a slot published on an
            // earlier row-iteration by another lane is fully visible before we compare against it.
            rewriter.create<mlir::func::CallOp>(l, scratchAcquireFn, mlir::ValueRange{});
            // A slot is a valid combine target only when fully PUBLISHED (next is a real pointer),
            // not when it is the "claiming" sentinel 1 -- IsRefValid (next != 0) would wrongly let
            // a concurrent same-key prober combine into a half-initialized slot mid-claim.
            auto publishedFn = deviceFns(rewriter).scratchSlotPublished();
            Value publishedI = rewriter.create<mlir::func::CallOp>(loc, publishedFn, mlir::ValueRange{nextPtr}).getResult(0);
            Value valid = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, publishedI, zero32);
            Value slotHash = rewriter.create<util::LoadElementOp>(loc, idxType, slotPtr, 1);
            Value hashEq = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, slotHash, hashed);
            Value validAndHash = rewriter.create<arith::AndIOp>(loc, valid, hashEq);
            auto mineIf = rewriter.create<scf::IfOp>(
               loc, validAndHash,
               [&](OpBuilder& b2, Location l2) { // candidate hit -> compare key
                  Value kRef = rewriter.create<util::TupleElementPtrOp>(loc, keyPtrType, scratchKvA, 0);
                  Value kMatch = buildKeyMatchesAt(b2, kRef);
                  Value m = rewriter.create<arith::ExtUIOp>(loc, rewriter.getI32Type(), kMatch);
                  b2.create<scf::YieldOp>(l2, m);
               },
               [&](OpBuilder& b2, Location l2) {
                  auto claimIf = rewriter.create<scf::IfOp>(
                     loc, valid,
                     [&](OpBuilder& b3, Location l3) { b3.create<scf::YieldOp>(l3, zero32); }, // other key -> shared
                     [&](OpBuilder& b3, Location l3) { // empty -> atomically claim (CAS), then init + publish
                        Value won = rewriter.create<mlir::func::CallOp>(loc, tryClaimFn, ValueRange{slotI8}).getResult(0);
                        Value wonB = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, won, zero32);
                        auto wonIf = rewriter.create<scf::IfOp>(
                           loc, wonB,
                           [&](OpBuilder& b4, Location l4) { // won the slot -> init identity, publish valid last
                              Value kRef = rewriter.create<util::TupleElementPtrOp>(loc, keyPtrType, scratchKvA, 0);
                              Value vRef = rewriter.create<util::TupleElementPtrOp>(loc, valPtrType, scratchKvA, 1);
                              keyStorageHelper.storeOrderedValues(kRef, lookupKey, rewriter, loc);
                              valStorageHelper.storeOrderedValues(vRef, hoistedInitVals, rewriter, loc);
                              Value hashRef = rewriter.create<util::TupleElementPtrOp>(loc, util::RefType::get(context, idxType), slotPtr, 1);
                              rewriter.create<util::StoreOp>(loc, hashed, hashRef, mlir::Value());
                              rewriter.create<mlir::func::CallOp>(l4, fenceFn, mlir::ValueRange{});
                              Value nextRef = rewriter.create<util::TupleElementPtrOp>(loc, util::RefType::get(context, i8PtrType), slotPtr, 0);
                              rewriter.create<util::StoreOp>(loc, slotI8, nextRef, mlir::Value());
                              b4.create<scf::YieldOp>(l4, one32);
                           },
                           [&](OpBuilder& b4, Location l4) { b4.create<scf::YieldOp>(l4, zero32); }); // lost CAS -> shared
                        b3.create<scf::YieldOp>(l3, wonIf.getResult(0));
                     });
                  b2.create<scf::YieldOp>(l2, claimIf.getResult(0));
               });
            b.create<scf::YieldOp>(l, mineIf.getResult(0));
         },
         [&](OpBuilder& b, Location l) { b.create<scf::YieldOp>(l, zero32); });
      Value isMineI32 = rewriter.create<mlir::func::CallOp>(loc, broadcastFn, ValueRange{groupMask, leaderIf.getResult(0)}).getResult(0);
      Value isMine = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, isMineI32, zero32);

      // Per-lane key verification. The scratch group is formed by HASH (match_any) and only the
      // leader checks the key; isMine is then broadcast to every same-hash lane. But same hash does
      // NOT imply same key (hash collision), so a colliding key's non-leader lanes would otherwise
      // combine into the leader's slot -> values land under the wrong key (non-deterministic
      // mis-distribution, total conserved; TPC-H Q7). Each lane independently confirms the slot's
      // stored key equals its own lookup key before combining into scratch; on mismatch it falls
      // back to the shared path (which resolves its own key). On cudaRT the leader published the key
      // before the broadcast's __shfl_sync, which orders the store for the rest of the warp; a
      // runtime without that ordering acquires in PreAggregationHTFragScratchAcquire.
      //
      // Guarded on scratchOk: this loads the slot's key even for rows whose leader routed them to
      // shared (isMine == 0), so with a null scratch it would dereference null.
      auto verifyIf = rewriter.create<scf::IfOp>(
         loc, scratchOk,
         [&](OpBuilder& b, Location l) {
            rewriter.create<mlir::func::CallOp>(l, scratchAcquireFn, mlir::ValueRange{});
            Value selfKeyRef = rewriter.create<util::TupleElementPtrOp>(l, keyPtrType, scratchKvA, 0);
            Value selfKeyMatches = buildKeyMatchesAt(b, selfKeyRef);
            b.create<scf::YieldOp>(l, selfKeyMatches);
         },
         [&](OpBuilder& b, Location l) {
            Value falseVal = rewriter.create<arith::ConstantIntOp>(l, 0, 1);
            b.create<scf::YieldOp>(l, falseVal);
         });
      isMine = rewriter.create<arith::AndIOp>(loc, isMine, verifyIf.getResult(0));

      // Both arms yield {valueRef, lock token}: the scratch slot's token or the directory position.
      // The reduce takes either through the same tryLockPreAggrHTEntry, whichever tier this lane took.
      auto sel = rewriter.create<scf::IfOp>(
         loc, isMine,
         [&](OpBuilder& b, Location l) { // mine: combine into warp-slot under its warp-local lock
            b.create<scf::YieldOp>(l, ValueRange{scratchValRef, scratchLock});
         },
         [&](OpBuilder& b, Location l) { // not mine: shared path (block-shared directory lock)
            auto shared = resolveShared();
            b.create<scf::YieldOp>(l, ValueRange{shared.valueRef, shared.lockToken});
         });
      return ResolvedEntry{sel.getResult(0), sel.getResult(1)};
   }
};

class LookupPreAggrHtFragmentCPU : public SubOpTupleStreamConsumerConversionPattern<subop::LookupOrInsertOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::LookupOrInsertOp>::SubOpTupleStreamConsumerConversionPattern;
   LogicalResult match(subop::LookupOrInsertOp lookupOp) const override {
      return fragmentTypeOf(lookupOp) ? success() : failure();
   }
   void rewrite(subop::LookupOrInsertOp lookupOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      HostFragmentLookup lookup(lookupOp, adaptor.getState(), rewriter, mapping, typeConverter);
      mapping.define(lookupOp.getRef(), lookup.resolve());
      rewriter.replaceTupleStream(lookupOp, mapping);
   }
};

class LookupPreAggrHtFragmentGPU : public SubOpTupleStreamConsumerConversionPattern<subop::LookupOrInsertOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::LookupOrInsertOp>::SubOpTupleStreamConsumerConversionPattern;
   LogicalResult match(subop::LookupOrInsertOp lookupOp) const override {
      return fragmentTypeOf(lookupOp) ? success() : failure();
   }
   void rewrite(subop::LookupOrInsertOp lookupOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      DeviceFragmentLookup lookup(lookupOp, adaptor.getState(), rewriter, mapping, typeConverter);
      auto entry = lookup.resolve();
      // The lock token is keyed by the lookup's ref column, for the reduce that combines into it.
      rewriter.preAggrLock.entryLockPositions[&lookupOp.getRef().getColumn()] = entry.lockToken;
      mapping.define(lookupOp.getRef(), entry.valueRef);
      rewriter.replaceTupleStream(lookupOp, mapping);
   }
};
} // namespace

void addPreAggrFragmentLookupPatternCPU(PatternRegistrar& patterns) {
   patterns.add<LookupPreAggrHtFragmentCPU>();
}
void addPreAggrFragmentLookupPatternGPU(PatternRegistrar& patterns) {
   patterns.add<LookupPreAggrHtFragmentGPU>();
}

} // namespace lingodb::compiler::subop_to_cf
