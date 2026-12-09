// Thread-local (CPU) and persistent kernel-local (GPU) state: creation and merging.
#include "../DeviceFunctions.h"
#include "../Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

// The size of one state of a kernel-local's wrapped type, as an index.
namespace {
mlir::Value kernelLocalStateSize(SubOpRewriter& rewriter, mlir::Location loc, mlir::Type wrapped, const mlir::TypeConverter* typeConverter) {
   if (mlir::isa<subop::SimpleStateType>(wrapped)) {
      auto loweredRef = mlir::cast<util::RefType>(typeConverter->convertType(wrapped));
      return rewriter.create<util::SizeOfOp>(loc, rewriter.getIndexType(), loweredRef.getElementType());
   }
   if (mlir::isa<subop::PreAggrHtFragmentType>(wrapped)) return rewriter.create<mlir::arith::ConstantIndexOp>(loc, gpuPreAggrFragmentSize);
   if (mlir::isa<subop::BufferType>(wrapped)) return rewriter.create<mlir::arith::ConstantIndexOp>(loc, gpuGrowingBufferSize);
   if (mlir::isa<subop::HeapType>(wrapped)) return rewriter.create<mlir::arith::ConstantIndexOp>(loc, gpuTopKHeapSize);
   if (mlir::isa<subop::PreAggrHtType>(wrapped)) return rewriter.create<mlir::arith::ConstantIndexOp>(loc, gpuPreAggrHtSize);
   llvm_unreachable("unknown kernel-local state type");
}
} // namespace

// Inside a GPU kernel, resolve this worker's persistent kernel-local slot from the i8* slot
// array (contiguous slots, stride == stateSize, so the existing merge runtime's contiguous
// indexing works). With doInit, initialize this worker's slot via the recipe (leader-gated +
// barrier for warp/block). The scan launch uses grid==#SM so every slot is initialized; the
// merge therefore folds all slots (untouched ones hold the identity -- a simple state's init
// values, written to all slots when the slot array is created -- and merge as a no-op).
// explicitWorkerId (optional): use this worker id instead of deriving it from the global thread
// id. The auto-sized merge kernel work-steals chunks of slots, so a thread's slot is determined by
// the stolen chunk, not its global id.
KernelLocalSlot resolveKernelLocalSlot(SubOpRewriter& rewriter, mlir::Value arrayI8Ref, subop::KernelLocalType klType, const KernelLocalLoweringInfo& info, mlir::TypeConverter* tc, mlir::Location loc, KLInitMode mode, mlir::Value explicitWorkerId) {
   mlir::OpBuilder& builder = rewriter;
   auto barePtrType = rewriter.getPtrType();
   mlir::Type wrapped = klType.getWrapped();
   mlir::Value stateSize = kernelLocalStateSize(rewriter, loc, wrapped, tc);
   // worker id by locality (unless the caller supplies one, e.g. a work-stealing merge)
   mlir::Value workerId;
   if (explicitWorkerId) {
      workerId = explicitWorkerId;
   } else {
      mlir::Value globalId = rewriter.create<mlir::gpu::GlobalIdOp>(loc, mlir::gpu::Dimension::x);
      if (info.locality == subop::KernelLocalityLvl::thread) {
         workerId = globalId;
      } else if (info.locality == subop::KernelLocalityLvl::warp) {
         mlir::Value warpSize = rewriter.create<mlir::arith::ConstantIndexOp>(loc, kGpuWarpSize);
         workerId = rewriter.create<mlir::arith::DivUIOp>(loc, globalId, warpSize);
      } else {
         workerId = rewriter.create<mlir::gpu::BlockIdOp>(loc, mlir::gpu::Dimension::x);
      }
   }
   // Slot layout: [marker (kKernelLocalMarkerBytes) | state (stateSize)], stride = fullSlot. The
   // marker bytes come first so the state sits at a fixed +marker offset. Passing fullSlot as the
   // merge runtime's "typeSize" makes its neighbor striding (&state[off*typeSize]) land on the
   // neighbor's state, so slots stay logically contiguous for the warp tree-merge despite the
   // interleaved marker (no separate array / no extra kernel argument needed).
   mlir::Value markerBytes = rewriter.create<mlir::arith::ConstantIndexOp>(loc, kKernelLocalMarkerBytes);
   mlir::Value headerBytes = rewriter.create<mlir::arith::ConstantIndexOp>(loc, kKernelLocalHeaderBytes);
   mlir::Value fullSlot = rewriter.create<mlir::arith::AddIOp>(loc, stateSize, markerBytes);
   // slots live after the per-state header: slotBase = array + header + fullSlot*workerId
   mlir::Value slotOffset = rewriter.create<mlir::arith::AddIOp>(loc, headerBytes, rewriter.create<mlir::arith::MulIOp>(loc, fullSlot, workerId));
   mlir::Value slotBase = rewriter.create<util::ArrayElementPtrOp>(loc, barePtrType, arrayI8Ref, slotOffset);
   mlir::Value statePtr = rewriter.create<util::ArrayElementPtrOp>(loc, barePtrType, slotBase, markerBytes);
   // The merge folds every slot; untouched slots hold the identity (a simple state's init values /
   // empty buffer / empty fragment), so we never null them out (a nulled neighbor would break the
   // warp tree merge).
   mlir::Value markerSet = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
   if (mode == KLInitMode::Construct) {
      // Record the live worker count into the per-state header so the merge can skip the dead tail.
      // Every launched worker constructs its slot at kernel entry, so the populated slots are the
      // contiguous prefix [0, totalWorkers); totalWorkers = gridDim.x * workersPerBlock. One thread
      // writes it; atomicMax keeps the max across multiple writer kernels (multi-writer/P6).
      mlir::Value gridDimX = rewriter.create<mlir::gpu::GridDimOp>(loc, mlir::gpu::Dimension::x);
      mlir::Value blockDimX = rewriter.create<mlir::gpu::BlockDimOp>(loc, mlir::gpu::Dimension::x);
      mlir::Value totalWorkers;
      if (info.locality == subop::KernelLocalityLvl::thread) {
         totalWorkers = rewriter.create<mlir::arith::MulIOp>(loc, gridDimX, blockDimX);
      } else if (info.locality == subop::KernelLocalityLvl::warp) {
         // warps per block = ceil(blockDim/32): a partial warp (e.g. the block=1 launch of a
         // singleton simple-state scan that materializes a warp-local buffer) still owns warp 0, so
         // floor would record liveCount=0 and the merge would fold nothing -> empty buffer (TPC-H
         // q11's scalar-subquery threshold buffer). totalWorkers = gridDim * ceil(blockDim/32).
         mlir::Value warpSz = rewriter.create<mlir::arith::ConstantIndexOp>(loc, kGpuWarpSize);
         mlir::Value w31 = rewriter.create<mlir::arith::ConstantIndexOp>(loc, kGpuWarpSize - 1);
         mlir::Value warpsPerBlock = rewriter.create<mlir::arith::DivUIOp>(loc, rewriter.create<mlir::arith::AddIOp>(loc, blockDimX, w31), warpSz);
         totalWorkers = rewriter.create<mlir::arith::MulIOp>(loc, gridDimX, warpsPerBlock);
      } else {
         totalWorkers = gridDimX;
      }
      mlir::Value zeroIdxG = rewriter.create<mlir::arith::ConstantOp>(loc, builder.getIntegerAttr(builder.getIndexType(), 0));
      // Construct mode is the scan-init path (never uses an explicit worker id), so resolve the
      // global thread id here for the single-writer guard.
      mlir::Value globalId = rewriter.create<mlir::gpu::GlobalIdOp>(loc, mlir::gpu::Dimension::x);
      mlir::Value isThread0 = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, globalId, zeroIdxG);
      auto maxFn = deviceFns(rewriter).atomicMaxU64();
      rewriter.create<mlir::scf::IfOp>(loc, isThread0, [&](mlir::OpBuilder& b, mlir::Location loc) {
         mlir::Value totalI64 = b.create<mlir::arith::IndexCastUIOp>(loc, builder.getI64Type(), totalWorkers);
         b.create<mlir::func::CallOp>(loc, maxFn, mlir::ValueRange{arrayI8Ref, totalI64});
         b.create<mlir::scf::YieldOp>(loc);
      });
   }
   if (mode == KLInitMode::Construct && info.constructElementType) {
      // Lazy, on-demand init: the worker owning this slot constructs it on first touch, gated by the
      // slot's marker so a re-entering kernel (multi-writer) does not re-initialize it. SimpleState
      // has no constructElementType: its slots already hold its init values (see
      // CreateKernelLocalOpLoweringCPU), so we skip it.
      mlir::Value leader;
      if (info.locality != subop::KernelLocalityLvl::thread) {
         mlir::Value localId;
         if (info.locality == subop::KernelLocalityLvl::warp) {
            localId = rewriter.create<mlir::gpu::LaneIdOp>(loc, builder.getIntegerAttr(builder.getIndexType(), kGpuWarpSize));
         } else {
            localId = rewriter.create<mlir::gpu::ThreadIdOp>(loc, mlir::gpu::Dimension::x);
         }
         mlir::Value zeroIdx = rewriter.create<mlir::arith::ConstantOp>(loc, builder.getIntegerAttr(builder.getIndexType(), 0));
         leader = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, localId, zeroIdx);
      } else {
         leader = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
      }
      // marker (i64) lives in the first 8 bytes of the slot; 0 => not yet constructed.
      mlir::Value markerRef = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(rewriter.getContext(), builder.getI64Type()), slotBase);
      mlir::Value markerVal = rewriter.create<util::LoadOp>(loc, markerRef);
      mlir::Value zero64 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 0, 64);
      mlir::Value notYet = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, markerVal, zero64);
      mlir::Value doConstruct = rewriter.create<mlir::arith::AndIOp>(loc, leader, notYet);
      mlir::Value typeSize = rewriter.create<util::SizeOfOp>(loc, builder.getIndexType(), info.constructElementType);
      mlir::Value typeSizeI32 = rewriter.create<mlir::arith::IndexCastUIOp>(loc, builder.getI32Type(), typeSize);
      rewriter.create<mlir::scf::IfOp>(loc, doConstruct, [&](mlir::OpBuilder& b, mlir::Location loc) {
         if (mlir::isa<subop::BufferType>(wrapped)) {
            auto ctorFn = deviceFns(rewriter).GrowingBufferConstruct();
            mlir::Value cap = b.create<mlir::arith::ConstantIntOp>(loc, kDefaultBufferCapacity, 32);
            b.create<mlir::func::CallOp>(loc, ctorFn, mlir::ValueRange{statePtr, cap, typeSizeI32});
         } else if (mlir::isa<subop::HeapType>(wrapped)) {
            // construct the per-block heap slot: allocate its data array + init bookkeeping.
            auto ctorFn = deviceFns(rewriter).HeapConstruct();
            mlir::Value maxElems = b.create<mlir::arith::ConstantIntOp>(loc, info.heapMaxElements, 32);
            b.create<mlir::func::CallOp>(loc, ctorFn, mlir::ValueRange{statePtr, maxElems, typeSizeI32});
         } else { // PreAggrHtFragment
            // Use the scratch-allocating ctor variant when the thread-private scratch agg path is on.
            static const bool useScratch = true; // warp-local scratch aggregation now always on
            // nSlots: the dedup-directory slot count the lowering masks positions with
            // (gpuPreAggrCacheSlots()), so the device ctor sizes/zeroes the directory consistently.
            auto ctorFn = (useScratch ? deviceFns(rewriter).PreAggregationHTFragConstructScratch() : deviceFns(rewriter).PreAggregationHTFragConstruct());
            mlir::Value nSlots = b.create<mlir::arith::ConstantIntOp>(loc, gpuPreAggrCacheSlots(), 32);
            b.create<mlir::func::CallOp>(loc, ctorFn, mlir::ValueRange{statePtr, typeSizeI32, nSlots});
         }
         b.create<util::StoreOp>(loc, b.create<mlir::arith::ConstantIntOp>(loc, 1, 64), markerRef, mlir::Value());
         b.create<mlir::scf::YieldOp>(loc);
      });
      if (info.locality != subop::KernelLocalityLvl::thread) {
         rewriter.create<mlir::gpu::BarrierOp>(loc); // all sharers wait until the leader has constructed the slot
      }
   }
   if (mode == KLInitMode::Construct && mlir::isa<subop::PreAggrHtFragmentType>(wrapped)) {
      // PreAggrHtFragment only: its __shared__ dedup cache does not persist across kernels, so
      // (re)bind it to this kernel cooperatively by all threads (independent of construction).
      auto rebindFn = deviceFns(rewriter).PreAggregationHTFragRebindCache();
      rewriter.create<mlir::func::CallOp>(loc, rebindFn, mlir::ValueRange{statePtr});
   }
   return {statePtr, markerSet};
}

class CreateThreadLocalLowering : public SubOpConversionPattern<subop::CreateThreadLocalOp> {
   public:
   using SubOpConversionPattern<subop::CreateThreadLocalOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::CreateThreadLocalOp createThreadLocal, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      static size_t id = 0;
      ModuleOp parentModule = createThreadLocal->getParentOfType<ModuleOp>();
      mlir::func::FuncOp funcOp;
      auto loc = createThreadLocal->getLoc();
      auto i8PtrType = rewriter.getPtrType();
      rewriter.atStartOf(parentModule.getBody(), [&](SubOpRewriter& rewriter) {
         funcOp = rewriter.create<mlir::func::FuncOp>(parentModule.getLoc(), "thread_local_init" + std::to_string(id++), mlir::FunctionType::get(getContext(), TypeRange({i8PtrType}), TypeRange(i8PtrType)));
      });
      auto* funcBody = new Block;
      mlir::Value funcArg = funcBody->addArgument(i8PtrType, loc);
      funcOp.getBody().push_back(funcBody);
      mlir::Block* newBlock = new Block;
      mlir::OpBuilder builder(rewriter.getContext());
      llvm::SmallVector<mlir::Operation*> toInsert;
      builder.setInsertionPointToStart(newBlock);
      mlir::Value argRef = newBlock->addArgument(util::RefType::get(rewriter.getI8Type()), createThreadLocal.getLoc());
      argRef = builder.create<util::GenericMemrefCastOp>(createThreadLocal->getLoc(), util::RefType::get(rewriter.getContext(), i8PtrType), argRef);
      for (auto& op : createThreadLocal.getInitFn().front().getOperations()) {
         toInsert.push_back(&op);
      }
      for (auto* op : toInsert) {
         op->remove();
         builder.insert(op);
      }
      llvm::SmallVector<mlir::Value> toStore;
      llvm::SmallVector<mlir::Operation*> toDelete;
      newBlock->walk([&](tuples::GetParamVal op) {
         builder.setInsertionPointAfter(op);
         auto idx = toStore.size();
         toStore.push_back(op.getParam());
         mlir::Value rawPtr = builder.create<util::LoadOp>(createThreadLocal->getLoc(), argRef, builder.create<mlir::arith::ConstantIndexOp>(loc, idx));
         mlir::Value ptr = builder.create<util::GenericMemrefCastOp>(loc, util::RefType::get(rewriter.getContext(), op.getParam().getType()), rawPtr);
         mlir::Value value = builder.create<util::LoadOp>(loc, ptr);
         op.replaceAllUsesWith(value);
         toDelete.push_back(op);
      });
      for (auto* op : toDelete) {
         op->erase();
      }
      rewriter.atStartOf(funcBody, [&](SubOpRewriter& rewriter) {
         rewriter.inlineBlock<tuples::ReturnOpAdaptor>(newBlock, mlir::ValueRange{funcArg}, [&](tuples::ReturnOpAdaptor adaptor) {
            mlir::Value unrealized = rewriter.create<mlir::UnrealizedConversionCastOp>(createThreadLocal->getLoc(), createThreadLocal.getType().getWrapped(), adaptor.getResults()[0]).getOutputs()[0];
            mlir::Value casted = rewriter.create<util::GenericMemrefCastOp>(createThreadLocal->getLoc(), i8PtrType, unrealized);
            rewriter.create<mlir::func::ReturnOp>(loc, casted);
         });
         delete newBlock;
      });
      auto ptrSize = rewriter.create<util::SizeOfOp>(loc, rewriter.getIndexType(), i8PtrType);
      auto numPtrs = rewriter.create<mlir::arith::ConstantIndexOp>(loc, toStore.size());
      auto bytes = rewriter.create<mlir::arith::MulIOp>(loc, ptrSize, numPtrs);

      Value arg = rt::ExecutionContext::allocStateRaw(rewriter, loc)({bytes})[0];
      arg = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(rewriter.getContext(), i8PtrType), arg);
      for (size_t i = 0; i < toStore.size(); i++) {
         Value storeSize = rewriter.create<util::SizeOfOp>(loc, rewriter.getIndexType(), toStore[i].getType());
         Value valPtrOrig = rt::ExecutionContext::allocStateRaw(rewriter, loc)({storeSize})[0];
         Value valPtr = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(toStore[i].getType()), valPtr);
         rewriter.create<util::StoreOp>(loc, toStore[i], valPtr, mlir::Value());
         rewriter.create<util::StoreOp>(loc, valPtrOrig, arg, rewriter.create<mlir::arith::ConstantIndexOp>(loc, i));
      }
      Value functionPointer = rewriter.create<mlir::func::ConstantOp>(loc, funcOp.getFunctionType(), SymbolRefAttr::get(rewriter.getStringAttr(funcOp.getSymName())));
      rewriter.replaceOp(createThreadLocal, rt::ThreadLocal::create(rewriter, loc)({functionPointer, arg}));
      return mlir::success();
   }
};

class MergeIntoOpLoweringGPU : public SubOpConversionPattern<subop::MergeIntoOp> {
   public:
   using SubOpConversionPattern<subop::MergeIntoOp>::SubOpConversionPattern;

   // The device function `merge_fn_N(i8* dst, i8* src)` that folds one kernel-local state into
   // another, by the wrapped state type: a simple state through the op's combine region; a buffer,
   // fragment or heap through its runtime merge. The merge runtime (merge*ToGlobal) calls it in its
   // tree reductions and for the final fold into the global state.
   mlir::func::FuncOp buildSlotMergeFn(subop::MergeIntoOp mergeIntoOp, SubOpRewriter& rewriter) const {
      static uint32_t fnIdCounter{0};
      auto loc = mergeIntoOp->getLoc();
      mlir::Type wrappedReturnType = mergeIntoOp.getKernelLocal().getType().getWrapped();
      mlir::func::FuncOp mergeDeviceFunc;
      mlir::FunctionType mergeDeviceFuncType = mlir::FunctionType::get(rewriter.getContext(), {rewriter.getI8PtrType(), rewriter.getI8PtrType()}, {});
      rewriter.atStartOf(rewriter.getGPUModule().getBody(), [&](SubOpRewriter& rewriter) {
         mergeDeviceFunc = rewriter.create<mlir::func::FuncOp>(loc, "merge_fn_" + std::to_string(fnIdCounter++), mergeDeviceFuncType);
      });
      mlir::Block* mergeDeviceFuncBody = new Block;
      mergeDeviceFuncBody->addArgument(rewriter.getI8PtrType(), loc);
      mergeDeviceFuncBody->addArgument(rewriter.getI8PtrType(), loc);
      if (auto simpleState = mlir::dyn_cast_or_null<subop::SimpleStateType>(wrappedReturnType)) {
         EntryStorageHelper storageHelper(mergeIntoOp, simpleState.getMembers(), false, typeConverter);
         rewriter.atStartOf(mergeDeviceFuncBody, [&](SubOpRewriter& rewriter) {
            mlir::Value dst = mergeDeviceFuncBody->getArgument(0);
            if (kGpuDeviceCoherentLockedCombine) {
               // The global state is merged into by every thread block under one lock (see ReduceLock.cpp).
               auto coherentDst = rewriter.create<util::GenericMemrefCastOp>(loc, dst.getType(), dst);
               coherentDst->setAttr("device_coherent", mlir::UnitAttr::get(rewriter.getContext()));
               dst = coherentDst;
            }
            auto leftValues = storageHelper.getValueMap(dst, rewriter, loc);
            auto rightValues = storageHelper.getValueMap(mergeDeviceFuncBody->getArgument(1), rewriter, loc);
            std::vector<mlir::Value> args;
            args.insert(args.end(), leftValues.begin(), leftValues.end());
            args.insert(args.end(), rightValues.begin(), rightValues.end());
            for (size_t i = 0; i < args.size(); i++) {
               auto expectedType = mergeIntoOp.getCombineFn().front().getArgument(i).getType();
               if (args[i].getType() != expectedType) {
                  args[i] = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, expectedType, args[i]).getResult(0);
               }
            }
            mlir::Block* combineFn = &mergeIntoOp.getCombineFn().front();
            rewriter.inlineBlock<tuples::ReturnOpAdaptor>(combineFn, args, [&](tuples::ReturnOpAdaptor adaptor) {
               storageHelper.storeOrderedValues(dst, adaptor.getResults(), rewriter, loc);
            });
            rewriter.create<mlir::func::ReturnOp>(loc);
         });
      } else if (auto growingBufState = mlir::dyn_cast_or_null<subop::BufferType>(wrappedReturnType)) {
         mlir::func::FuncOp mergeIntoDeviceFunc = deviceFns(rewriter).GrowingBufferMergeIntoLeft();
         rewriter.atStartOf(mergeDeviceFuncBody, [&](SubOpRewriter& rewriter) {
            mlir::Value dst = mergeDeviceFuncBody->getArgument(0);
            mlir::Value src = mergeDeviceFuncBody->getArgument(1);
            rewriter.create<mlir::func::CallOp>(loc, mergeIntoDeviceFunc, mlir::ValueRange{dst, src});
            rewriter.create<mlir::func::ReturnOp>(loc);
         });
      } else if (auto preAggrHTFrag = mlir::dyn_cast_or_null<subop::PreAggrHtFragmentType>(wrappedReturnType)) {
         mlir::func::FuncOp mergeIntoDeviceFunc = deviceFns(rewriter).PreAggregationHTFragMergeIntoLeft();
         rewriter.atStartOf(mergeDeviceFuncBody, [&](SubOpRewriter& rewriter) {
            mlir::Value dst = mergeDeviceFuncBody->getArgument(0);
            mlir::Value src = mergeDeviceFuncBody->getArgument(1);
            rewriter.create<mlir::func::CallOp>(loc, mergeIntoDeviceFunc, mlir::ValueRange{dst, src});
            rewriter.create<mlir::func::ReturnOp>(loc);
         });
      } else if (mlir::isa<subop::HeapType>(wrappedReturnType)) {
         // TopK: merge each block-local heap into the global heap, reusing the heap's comparator
         // (rebuilt as a device function, threaded through the topk_id on this merge op).
         int64_t topkId = mergeIntoOp->getAttrOfType<mlir::IntegerAttr>("topk_id").getInt();
         mlir::func::FuncOp cmpFn = buildHeapCompareDeviceFn(topkId, rewriter, typeConverter, loc);
         auto cmpFnType = cmpFn.getFunctionType();
         mlir::func::FuncOp heapMergeFn = deviceFns(rewriter).HeapMergeIntoLeft(cmpFnType);
         rewriter.atStartOf(mergeDeviceFuncBody, [&](SubOpRewriter& rewriter) {
            mlir::Value dst = mergeDeviceFuncBody->getArgument(0);
            mlir::Value src = mergeDeviceFuncBody->getArgument(1);
            mlir::Value cmpPtr = rewriter.create<mlir::func::ConstantOp>(loc, cmpFnType, SymbolRefAttr::get(rewriter.getStringAttr(cmpFn.getSymName())));
            rewriter.create<mlir::func::CallOp>(loc, heapMergeFn, mlir::ValueRange{dst, src, cmpPtr});
            rewriter.create<mlir::func::ReturnOp>(loc);
         });
      } else {
         llvm::dbgs() << "UNKNOWN  TYPE " << wrappedReturnType << "\n";
         assert(0);
      }
      assert(mergeDeviceFunc.getBlocks().empty());
      mergeDeviceFunc.getBlocks().push_back(mergeDeviceFuncBody);
      return mergeDeviceFunc;
   }

   LogicalResult matchAndRewrite(subop::MergeIntoOp mergeIntoOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto loc = mergeIntoOp->getLoc();
      auto* ctxt = rewriter.getContext();

      mlir::Type wrappedReturnType = mergeIntoOp.getKernelLocal().getType().getWrapped();

      // [GPU module] the slot merge function, and the runtime merges that take its pointer.
      mlir::func::FuncOp mergeDeviceFunc = buildSlotMergeFn(mergeIntoOp, rewriter);
      mlir::func::FuncOp mergeThreadToGlobal = deviceFns(rewriter).mergeThreadToGlobal(mergeDeviceFunc.getFunctionType());
      mlir::func::FuncOp mergeWarpToGlobal = deviceFns(rewriter).mergeWarpToGlobal(mergeDeviceFunc.getFunctionType());
      mlir::func::FuncOp mergeThreadBlockToGlobal = deviceFns(rewriter).mergeThreadBlockToGlobal(mergeDeviceFunc.getFunctionType());

      // [Kernel] standalone merge kernel: its blocks steal chunks of contiguous slots (StealBatch)
      //    and each worker merges the slot it resolves into the global. Slots the scan never
      //    touched hold the merge identity, so every slot is folded (slot.markerSet is constant
      //    true, the null-local select below never picks null).
      auto klType = mergeIntoOp.getKernelLocal().getType();
      KernelLocalLoweringInfo info{klType.getLocality(), wrappedReturnType, nullptr};
      mlir::Block* kernelBody = rewriter.getGPUKernelBody();
      mlir::Value globalArg = kernelBody->addArgument(rewriter.getLLVMPtrType(), loc);
      mlir::Value arrayArg = kernelBody->addArgument(rewriter.getLLVMPtrType(), loc);
      // StealBatch's per-launch counter: this kernel uses gpu.launch_func directly (not
      // iterateGPU), so it is a plain 3rd kernel arg rather than a step-requirements extra.
      mlir::Value mergeCounterArg = kernelBody->addArgument(rewriter.getLLVMPtrType(), loc);
      rewriter.atStartOf(kernelBody, [&](SubOpRewriter& rewriter) {
         mlir::Value arrayI8 = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, rewriter.getI8PtrType(), arrayArg).getResult(0);
         mlir::Value refGlobal = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, rewriter.getI8PtrType(), globalArg).getResult(0);
         mlir::Value mergeCounter = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, rewriter.getI8PtrType(), mergeCounterArg).getResult(0);
         // The scan populated a contiguous prefix [0, liveCount) of the slots (recorded in the
         // per-state header). This kernel is launched AUTO-SIZED (mgpu picks grid/block for the
         // kernel's own occupancy -- so a heavy string-comparator merge gets a smaller block and
         // never hits CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES). Auto-sizing means grid*block no longer
         // matches the slot count, so -- like the table scan -- we WORK-STEAL coverage: each block
         // steals a chunk of `blockWorkers` (== blockDim threads, or blockDim/32 warps) CONTIGUOUS
         // slots, folds it (the merge runtime's warp/block tree-reduce strides neighbor slots, so
         // the chunk must be contiguous and block-sized), and steals the next. StealBatch is
         // block-uniform, so every thread runs the same #iterations and the merge's block barriers
         // stay well-formed. The final chunk may straddle liveCount; its tail slots are zeroed
         // padding (== merge identity), safe to fold (the array is padded by one max block).
         mlir::Value liveRef = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(ctxt, rewriter.getI64Type()), arrayI8);
         mlir::Value liveCount = rewriter.create<util::LoadOp>(loc, liveRef);
         mlir::Value liveCountIdx = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getIndexType(), liveCount);
         mlir::Value blockDimX = rewriter.create<mlir::gpu::BlockDimOp>(loc, mlir::gpu::Dimension::x);
         mlir::Value threadIdX = rewriter.create<mlir::gpu::ThreadIdOp>(loc, mlir::gpu::Dimension::x);
         mlir::Value blockWorkers, localWorker;
         if (info.locality == subop::KernelLocalityLvl::thread) {
            blockWorkers = blockDimX;
            localWorker = threadIdX;
         } else if (info.locality == subop::KernelLocalityLvl::warp) {
            // warps per block = ceil(blockDim/32) (matches the live-worker count; also avoids a
            // divide-by-zero if a block ever has <32 threads).
            mlir::Value warpSz = rewriter.create<mlir::arith::ConstantIndexOp>(loc, kGpuWarpSize);
            mlir::Value w31 = rewriter.create<mlir::arith::ConstantIndexOp>(loc, kGpuWarpSize - 1);
            blockWorkers = rewriter.create<mlir::arith::DivUIOp>(loc, rewriter.create<mlir::arith::AddIOp>(loc, blockDimX, w31), warpSz);
            localWorker = rewriter.create<mlir::arith::DivUIOp>(loc, threadIdX, warpSz);
         } else {
            blockWorkers = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 1);
            localWorker = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 0);
         }
         // numChunks = ceil(liveCount / blockWorkers)
         mlir::Value one = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 1);
         mlir::Value bwMinus1 = rewriter.create<mlir::arith::SubIOp>(loc, blockWorkers, one);
         mlir::Value numChunksIdx = rewriter.create<mlir::arith::DivUIOp>(loc, rewriter.create<mlir::arith::AddIOp>(loc, liveCountIdx, bwMinus1), blockWorkers);
         mlir::Value numChunks = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getI32Type(), numChunksIdx);
         buildStealBatchLoop(rewriter, loc, mergeCounter, numChunks, [&](SubOpRewriter& rewriter, mlir::Value chunkIdx) {
            mlir::Value chunkIdxIdx = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getIndexType(), chunkIdx);
            mlir::Value base = rewriter.create<mlir::arith::MulIOp>(loc, chunkIdxIdx, blockWorkers);
            mlir::Value workerId = rewriter.create<mlir::arith::AddIOp>(loc, base, localWorker);
            auto slot = resolveKernelLocalSlot(rewriter, arrayI8, klType, info, typeConverter, loc, KLInitMode::None, workerId);
            if (mlir::isa<subop::BufferType>(wrappedReturnType)) {
               // Lock-free buffer merge: reserve the global chunk-descriptor array once (sized to
               // liveCount * kReserveChunksPerWorker so it never grows), then each live warp atomically
               // appends its own chunk descriptors. No warp/block tree reduction, no global spinlock.
               auto reserveFn = deviceFns(rewriter).reserveGlobalBufferOnce();
               auto appendFn = deviceFns(rewriter).bufferAppendLockFree();
               mlir::Value kFactor = rewriter.create<mlir::arith::ConstantIndexOp>(loc, kReserveChunksPerWorker);
               mlir::Value reserveCount = rewriter.create<mlir::arith::MulIOp>(loc, liveCountIdx, kFactor);
               mlir::Value reserveCountI32 = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getI32Type(), reserveCount);
               rewriter.create<mlir::func::CallOp>(loc, reserveFn, mlir::ValueRange{refGlobal, reserveCountI32});
               rewriter.create<mlir::func::CallOp>(loc, appendFn, mlir::ValueRange{refGlobal, slot.statePtr});
            } else if (mlir::isa<subop::HeapType>(wrappedReturnType)) {
               // TopK: the leader of each local heap appends its rows to the TopKGather
               // (HeapAppendToGlobal); the read-out sorts them and emits the first K.
               auto heapAppendFn = deviceFns(rewriter).HeapAppendToGlobal();
               // Exactly one thread per local heap appends it once. The slot is shared by all threads
               // that map to `localWorker`, so the appending "leader" must match the locality: a
               // thread-block-local heap is owned by the whole block (thread 0 appends), a warp-local
               // heap by 32 lanes (lane 0), a thread-local heap by a single thread (it appends itself).
               // Using a warp leader unconditionally double-appends a block-local heap once per warp.
               mlir::Value tidH = rewriter.create<mlir::gpu::ThreadIdOp>(loc, mlir::gpu::Dimension::x);
               mlir::Value zeroH = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 0);
               mlir::Value isLeaderH;
               if (info.locality == subop::KernelLocalityLvl::thread) {
                  isLeaderH = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
               } else if (info.locality == subop::KernelLocalityLvl::warp) {
                  mlir::Value c32h = rewriter.create<mlir::arith::ConstantIndexOp>(loc, kGpuWarpSize);
                  mlir::Value laneH = rewriter.create<mlir::arith::RemUIOp>(loc, tidH, c32h);
                  isLeaderH = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, laneH, zeroH);
               } else { // thread_block: one heap per block -> only thread 0 appends
                  isLeaderH = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, tidH, zeroH);
               }
               mlir::Value doAppend = rewriter.create<mlir::arith::AndIOp>(loc, isLeaderH, slot.markerSet);
               rewriter.create<mlir::scf::IfOp>(loc, doAppend, [&](mlir::OpBuilder& b, mlir::Location l) {
                  b.create<mlir::func::CallOp>(l, heapAppendFn, mlir::ValueRange{refGlobal, slot.statePtr});
                  b.create<mlir::scf::YieldOp>(l);
               });
            } else {
               mlir::Value stateSize = kernelLocalStateSize(rewriter, loc, wrappedReturnType, typeConverter);
               mlir::Value nullLocal = rewriter.create<util::InvalidRefOp>(loc, rewriter.getI8PtrType());
               mlir::Value refLocal = rewriter.create<mlir::arith::SelectOp>(loc, slot.markerSet, slot.statePtr, nullLocal);
               mlir::Value lockPtr = rewriter.create<util::ArrayElementPtrOp>(loc, rewriter.getI8PtrType(), refGlobal, stateSize);
               if (mlir::isa<subop::PreAggrHtFragmentType>(wrappedReturnType)) {
                  lockPtr = rewriter.create<util::InvalidRefOp>(loc, rewriter.getI8PtrType());
               }
               mlir::Value mergeDeviceFuncPtr = rewriter.create<mlir::func::ConstantOp>(loc, mergeDeviceFunc.getFunctionType(), FlatSymbolRefAttr::get(ctxt, mergeDeviceFunc.getSymName()));
               // The merge runtime strides neighbor slots by this "typeSize"; slots are [marker|state]
               // with stride stateSize + kKernelLocalMarkerBytes, so pass the full slot stride (the
               // mergeFn itself still operates on the +marker state pointer / state layout).
               mlir::Value markerBytes = rewriter.create<mlir::arith::ConstantIndexOp>(loc, kKernelLocalMarkerBytes);
               mlir::Value fullSlot = rewriter.create<mlir::arith::AddIOp>(loc, stateSize, markerBytes);
               mlir::Value fullSlotAsI32 = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getI32Type(), fullSlot);
               if (info.locality == subop::KernelLocalityLvl::thread) {
                  rewriter.create<mlir::func::CallOp>(loc, mergeThreadToGlobal, mlir::ValueRange{refGlobal, refLocal, lockPtr, mergeDeviceFuncPtr, fullSlotAsI32});
               } else if (info.locality == subop::KernelLocalityLvl::warp) {
                  rewriter.create<mlir::func::CallOp>(loc, mergeWarpToGlobal, mlir::ValueRange{refGlobal, refLocal, lockPtr, mergeDeviceFuncPtr, fullSlotAsI32});
               } else {
                  rewriter.create<mlir::func::CallOp>(loc, mergeThreadBlockToGlobal, mlir::ValueRange{refGlobal, refLocal, lockPtr, mergeDeviceFuncPtr});
               }
            }
         });
      });
      mlir::gpu::GPUFuncOp kernel = rewriter.finalizeGPUKernel();

      // [Wrapper/launch] AUTO-SIZED launch (the -1 sentinel; mgpuLaunchKernel picks an
      // occupancy-optimal grid/block for THIS kernel's register footprint, clamped to the device
      // caps the slot array is sized for). A heavy string-comparator merge thus gets a block that
      // fits its registers instead of a fixed 1024 that overflows the register file
      // (CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES). The in-kernel StealBatch loop covers every slot
      // regardless of the chosen geometry. Mirrors the table scan's auto-sized launch.
      {
         mlir::gpu::AsyncTokenType tokenType = mlir::gpu::AsyncTokenType::get(ctxt);
         mlir::Value stream = rt::DeviceMemoryFuncs::getThreadStream(rewriter, loc)({})[0];
         mlir::Value launchStream = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, tokenType, stream).getResult(0);
         mlir::Value oneDim = rewriter.create<arith::ConstantOp>(loc, rewriter.getIntegerAttr(rewriter.getIndexType(), 1));
         mlir::Value autoDim = rewriter.create<arith::ConstantOp>(loc, rewriter.getIntegerAttr(rewriter.getIndexType(), -1));
         mlir::Value globalLLVMPtr = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, rewriter.getLLVMPtrType(), adaptor.getGlobalState()).getResult(0);
         mlir::Value arrayLLVMPtr = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, rewriter.getLLVMPtrType(), adaptor.getKernelLocal()).getResult(0);
         std::vector<mlir::Value> launchArgs{globalLLVMPtr, arrayLLVMPtr};
         // The launch's work-stealing counter, passed as a 3rd kernel arg to the kernel's StealBatch
         // loop (null if the runtime keeps its own).
         mlir::Value mergeCounterHost = rt::DeviceMemoryFuncs::getWorkStealingCounter(rewriter, loc)({})[0];
         mlir::Value mergeCounterLLVMPtr = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, rewriter.getLLVMPtrType(), mergeCounterHost).getResult(0);
         launchArgs.push_back(mergeCounterLLVMPtr);
         const auto blk = mlir::gpu::KernelDim3{.x = autoDim, .y = oneDim, .z = oneDim};
         const auto grd = mlir::gpu::KernelDim3{.x = autoDim, .y = oneDim, .z = oneDim};
         rewriter.launchGPUKernelAndWait(loc, kernel, ("MERGE_" + kernel.getName()).str(), grd, blk, 0, launchArgs, launchStream);
      }
      return mlir::success();
   }
};

class MergeOneToOneOpLoweringGPU : public SubOpConversionPattern<subop::MergeOneToOneOp> {
   public:
   using SubOpConversionPattern<subop::MergeOneToOneOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::MergeOneToOneOp mergeOneToOneOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      static uint32_t fnIdCounter{0};
      auto loc = mergeOneToOneOp->getLoc();
      auto* ctxt = rewriter.getContext();
      // A single runtime call is not enough as we have custom device functions eqFn, combineFn and host does not know their addresses.
      // Hence we need a GPU module with device functions eqFn, combineFn and deviceRT call to merge (merge takes pointers to eqFn and combineFn).
      mlir::gpu::GPUModuleOp gpuModule = rewriter.getGPUModule();
      // Step 1. Create eqFn and combineFn as device functions in GPUModuleOp
      mlir::func::FuncOp eqFn, combineFn, mergeFn;
      rewriter.atStartOf(gpuModule.getBody(), [&](SubOpRewriter& rewriter) {
         eqFn = rewriter.create<mlir::func::FuncOp>(loc, "ht_frag_merge_eqFn_" + std::to_string(fnIdCounter), mlir::FunctionType::get(ctxt, TypeRange({rewriter.getI8PtrType(), rewriter.getI8PtrType()}), TypeRange({rewriter.getI1Type()})));
         combineFn = rewriter.create<mlir::func::FuncOp>(loc, "ht_frag_merge_combineFn_" + std::to_string(fnIdCounter), mlir::FunctionType::get(ctxt, TypeRange({rewriter.getI8PtrType(), rewriter.getI8PtrType()}), {}));
         fnIdCounter++;
      });
      mergeFn = deviceFns(rewriter).mergeFragmentsToHT(eqFn.getFunctionType(), combineFn.getFunctionType());
      auto hashMapType = mlir::cast<subop::PreAggrHtType>(mergeOneToOneOp.getType());
      EntryStorageHelper keyStorageHelper(mergeOneToOneOp, hashMapType.getKeyMembers(), false, typeConverter);
      EntryStorageHelper valStorageHelper(mergeOneToOneOp, hashMapType.getValueMembers(), false, typeConverter);
      {
         auto* funcBody = new Block;
         Value left = funcBody->addArgument(rewriter.getI8PtrType(), loc);
         Value right = funcBody->addArgument(rewriter.getI8PtrType(), loc);
         combineFn.getBody().push_back(funcBody);
         rewriter.atStartOf(funcBody, [&](SubOpRewriter& rewriter) {
            if (!mergeOneToOneOp.getCombineFn().empty()) {
               auto kvType = getHtKVType(hashMapType, *typeConverter);
               auto kvPtrType = util::RefType::get(context, kvType);
               left = rewriter.create<util::GenericMemrefCastOp>(loc, kvPtrType, left);
               right = rewriter.create<util::GenericMemrefCastOp>(loc, kvPtrType, right);

               left = rewriter.create<util::TupleElementPtrOp>(loc, util::RefType::get(context, kvType.getType(1)), left, 1);
               right = rewriter.create<util::TupleElementPtrOp>(loc, util::RefType::get(context, kvType.getType(1)), right, 1);
               Value dest = left;
               auto leftValues = valStorageHelper.getValueMap(left, rewriter, loc);
               auto rightValues = valStorageHelper.getValueMap(right, rewriter, loc);
               Block* combineBlock = &mergeOneToOneOp.getCombineFn().front();
               // Window operator: the value members are per-group GrowingBuffers and the combine
               // region is a nested per-tuple pipeline (scan right buffer, materialize into left)
               // that cannot be inlined into a plain device function. Equal-key groups from two
               // block fragments are combined by the pointer-stealing device buffer merge instead
               // (mergeFragmentsToHT combines under its bucket lock).
               if (!combineBlock->getOps<subop::NestedExecutionGroupOp>().empty()) {
                  auto bufMergeFn = deviceFns(rewriter).GrowingBufferMergeBuffers();
                  llvm::SmallVector<mlir::Value> leftVec(leftValues.begin(), leftValues.end());
                  llvm::SmallVector<mlir::Value> rightVec(rightValues.begin(), rightValues.end());
                  for (auto [i, m] : llvm::enumerate(hashMapType.getValueMembers().getMembers())) {
                     assert(mlir::isa<subop::BufferType>(m.internal->type) && "nested combine group implies buffer-valued members");
                     rewriter.create<mlir::func::CallOp>(loc, bufMergeFn, mlir::ValueRange{leftVec[i], rightVec[i]});
                  }
               } else {
                  std::vector<mlir::Value> args;
                  args.insert(args.end(), leftValues.begin(), leftValues.end());
                  args.insert(args.end(), rightValues.begin(), rightValues.end());
                  for (size_t i = 0; i < args.size(); i++) {
                     auto expectedType = mergeOneToOneOp.getCombineFn().front().getArgument(i).getType();
                     if (args[i].getType() != expectedType) {
                        args[i] = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, expectedType, args[i]).getResult(0);
                     }
                  }
                  rewriter.inlineBlock<tuples::ReturnOpAdaptor>(combineBlock, args, [&](tuples::ReturnOpAdaptor adaptor) {
                     valStorageHelper.storeOrderedValues(dest, adaptor.getResults(), rewriter, loc);
                  });
               }
            }
            rewriter.create<mlir::func::ReturnOp>(loc);
         });
      }
      {
         auto* funcBody = new Block;
         Value left = funcBody->addArgument(rewriter.getI8PtrType(), loc);
         Value right = funcBody->addArgument(rewriter.getI8PtrType(), loc);
         eqFn.getBody().push_back(funcBody);
         rewriter.atStartOf(funcBody, [&](SubOpRewriter& rewriter) {
            auto leftKeys = keyStorageHelper.getValueMap(left, rewriter, loc);
            auto rightKeys = keyStorageHelper.getValueMap(right, rewriter, loc);
            std::vector<mlir::Value> args;
            args.insert(args.end(), leftKeys.begin(), leftKeys.end());
            args.insert(args.end(), rightKeys.begin(), rightKeys.end());
            auto res = inlineBlock(&mergeOneToOneOp.getEqFn().front(), rewriter, args)[0];
            rewriter.create<mlir::func::ReturnOp>(loc, res);
         });
      }

      // Step 2: Construct kernel body - add arguments and call the runtime merge (don't really care about ptr types here, the runtime reinterprets as it seems fit)
      mlir::Block* kernelBody = rewriter.getGPUKernelBody();
      Value preAggrHt = kernelBody->addArgument(rewriter.getLLVMPtrType(), loc);
      Value preAggrHtFrag = kernelBody->addArgument(rewriter.getLLVMPtrType(), loc);
      rewriter.atStartOf(kernelBody, [&](SubOpRewriter& rewriter) {
         Value combineFnPtr = rewriter.create<mlir::func::ConstantOp>(loc, combineFn.getFunctionType(), SymbolRefAttr::get(rewriter.getStringAttr(combineFn.getSymName())));
         Value eqFnPtr = rewriter.create<mlir::func::ConstantOp>(loc, eqFn.getFunctionType(), SymbolRefAttr::get(rewriter.getStringAttr(eqFn.getSymName())));
         rewriter.create<mlir::func::CallOp>(loc, mergeFn, mlir::ValueRange{preAggrHt, preAggrHtFrag, eqFnPtr, combineFnPtr});
      });
      mlir::gpu::GPUFuncOp kernel = rewriter.finalizeGPUKernel();

      // Step 3: Construct an inlined kernel call - construct/retrieve kernel parameters on the host side.
      // Direct merge (A2): grid = numPartitions * STRIPES (block owns partition p = blockIdx %
      // numPartitions). STRIPES MUST be 1: the merge kernel synchronizes the per-partition HT with
      // block scope (__threadfence_block), which is only valid if exactly one block touches each
      // partition. Using STRIPES>1 races (cross-block contention on a block-scoped lock).
      constexpr int64_t kFragMergeStripes = 1;
      mlir::Value launchGridDimX = rewriter.create<arith::ConstantIndexOp>(loc, gpuRT::PreAggregationHashtableFragment::numOutputPartitions * kFragMergeStripes);
      // The merge kernel inlines the query's eq/combine, so its register count is query-dependent;
      // the target says which block suits it (kGpuFragMergeBlockSize).
      mlir::Value launchBlockDimX = rewriter.create<arith::ConstantIndexOp>(loc, kGpuFragMergeBlockSize);
      mlir::gpu::AsyncTokenType tokenType = mlir::gpu::AsyncTokenType::get(ctxt);
      mlir::Value stream = rt::DeviceMemoryFuncs::getThreadStream(rewriter, loc)({})[0];
      mlir::Value launchStream = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, tokenType, stream).getResult(0);
      mlir::Value forUnusedLaunchDims = rewriter.create<arith::ConstantOp>(loc, rewriter.getIntegerAttr(rewriter.getIndexType(), 1));
      mlir::Value loweredTypeToSatisfyRTArg = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, rewriter.getI8PtrType(), mergeOneToOneOp.getSourceState()).getResult(0);
      mlir::Value htPtrDevice = rt::DeviceMemoryFuncs::initHtFromFragMetadata(rewriter, loc)({loweredTypeToSatisfyRTArg})[0];
      mlir::Value hashTableLLVMPtr = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, rewriter.getLLVMPtrType(), htPtrDevice).getResult(0);
      mlir::Value fragmentLLVMPtr = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, rewriter.getLLVMPtrType(), mergeOneToOneOp.getSourceState()).getResult(0);
      std::vector<mlir::Value> kernelLaunchArgumentsInOrder{hashTableLLVMPtr, fragmentLLVMPtr};
      const auto blk = mlir::gpu::KernelDim3{.x = launchBlockDimX, .y = forUnusedLaunchDims, .z = forUnusedLaunchDims};
      const auto grd = mlir::gpu::KernelDim3{.x = launchGridDimX, .y = forUnusedLaunchDims, .z = forUnusedLaunchDims};
      rewriter.launchGPUKernelAndWait(loc, kernel, ("FRAGTOHT_" + kernel.getName()).str(), grd, blk, 0, kernelLaunchArgumentsInOrder, launchStream);
      rewriter.replaceOp(mergeOneToOneOp, htPtrDevice);
      return mlir::success();
   }
};

// Lowers the (CPU) create_kernel_local step: allocate the persistent slot array
//   N * (kKernelLocalMarkerBytes + stateSize) bytes, zeroed (markers start uninitialized),
// and emit a device init fn (for lazy per-slot init in the consuming kernel). The handle
// result is the i8* array; per-query bookkeeping is recorded in QueryLoweringState::kernelLocalInfos.
class CreateKernelLocalOpLoweringCPU : public SubOpConversionPattern<subop::CreateKernelLocalOp> {
   public:
   using SubOpConversionPattern<subop::CreateKernelLocalOp>::SubOpConversionPattern;

   // Slots per resident block at the device caps (grid<=maxResidentBlocks, block<=kGpuMaxBlockSize):
   // thread -> 1024 threads/block, warp -> 32 warps/block, thread_block -> 1 per block.
   // numSlots = maxResidentBlocks * this. An auto-tuned scan launch stays within these caps.
   static int64_t localityFactor(subop::KernelLocalityLvl lvl) {
      if (lvl == subop::KernelLocalityLvl::thread) return kGpuMaxBlockSize;
      if (lvl == subop::KernelLocalityLvl::warp) return kGpuWarpsPerBlock;
      return 1;
   }

   LogicalResult matchAndRewrite(subop::CreateKernelLocalOp createKernelLocalOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto loc = createKernelLocalOp->getLoc();
      auto klType = createKernelLocalOp.getRes().getType();
      mlir::Type wrappedType = klType.getWrapped();
      auto locality = klType.getLocality();

      // Per-slot element type for lazy (on-demand) construction in the consuming kernel:
      //  - Buffer  -> the buffer's storage element type, Fragment -> the hashtable entry type.
      //  - SimpleState gets none: all its slots are written with its init values below.
      mlir::Type constructElementType{};
      int64_t heapMaxElements = 0;
      if (auto bufferType = mlir::dyn_cast<subop::BufferType>(wrappedType)) {
         EntryStorageHelper storageHelper(createKernelLocalOp, bufferType.getMembers(), false, typeConverter);
         constructElementType = storageHelper.getStorageType();
      } else if (auto fragType = mlir::dyn_cast<subop::PreAggrHtFragmentType>(wrappedType)) {
         constructElementType = getHtEntryType(fragType, *typeConverter);
      } else if (auto heapType = mlir::dyn_cast<subop::HeapType>(wrappedType)) {
         EntryStorageHelper storageHelper(createKernelLocalOp, heapType.getMembers(), heapType.hasLock(), typeConverter);
         constructElementType = storageHelper.getStorageType();
         heapMaxElements = heapType.getMaxElements();
      }

      KernelLocalLoweringInfo info{locality, wrappedType, constructElementType, heapMaxElements};
      // record bookkeeping keyed by the (stable) handle = the create step's result.
      auto kStep = createKernelLocalOp->getParentOfType<subop::ExecutionStepOp>();
      rewriter.getQueryState().kernelLocalInfos[kStep.getResult(0)] = info;

      // Allocate the persistent slot array, ZEROED, after the per-state header. Each slot is [marker
      // (kKernelLocalMarkerBytes) | state (stateSize)], stride == fullSlot. Zeroing means an
      // untouched buffer or fragment slot reads as the merge identity (empty buffer / empty
      // fragment) and its marker is 0 (== not yet constructed). A simple state's slots are then
      // written with its init values: zero is not its identity (a null sum would become 0, a min
      // would start at 0). numSlots is sized to the device caps (maxResidentBlocks * localityFactor) so
      // any auto-tuned scan fits. Slots are initialized lazily, on first touch, inside the consuming
      // kernel (see resolveKernelLocalSlot) — there is no dedicated ahead-of-time init kernel.
      mlir::Value stateSize = kernelLocalStateSize(rewriter, loc, wrappedType, typeConverter);
      mlir::Value markerBytes = rewriter.create<arith::ConstantIndexOp>(loc, kKernelLocalMarkerBytes);
      mlir::Value fullSlot = rewriter.create<arith::AddIOp>(loc, stateSize, markerBytes);
      mlir::Value maxBlocks = rt::DeviceMemoryFuncs::getMaxResidentBlocks(rewriter, loc)({})[0];
      mlir::Value maxBlocksIdx = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), maxBlocks);
      mlir::Value factor = rewriter.create<arith::ConstantIndexOp>(loc, localityFactor(locality));
      mlir::Value numSlots = rewriter.create<arith::MulIOp>(loc, maxBlocksIdx, factor);
      // Pad by kKernelLocalPadSlots (one max block) of headroom: the auto-sized merge work-steals chunks of
      // blockDim contiguous slots and the final chunk may straddle the live prefix; its warp/block
      // tree-reduce reads neighbor slots up to blockDim away, which must stay in bounds. The padding
      // slots stay zeroed (== merge identity), so reading them is a no-op.
      mlir::Value pad = rewriter.create<arith::ConstantIndexOp>(loc, kKernelLocalPadSlots);
      numSlots = rewriter.create<arith::AddIOp>(loc, numSlots, pad);
      mlir::Value headerBytes = rewriter.create<arith::ConstantIndexOp>(loc, kKernelLocalHeaderBytes);
      mlir::Value allocSize = rewriter.create<arith::AddIOp>(loc, headerBytes, rewriter.create<arith::MulIOp>(loc, numSlots, fullSlot));
      mlir::Value arrayPtr = rt::DeviceMemoryFuncs::getZeroedPtrForArray(rewriter, loc)({allocSize})[0];
      if (auto simpleStateType = mlir::dyn_cast<subop::SimpleStateType>(wrappedType); simpleStateType && !createKernelLocalOp.getInitFn().empty()) {
         // The init values, computed on the host into one state, then copied to every slot.
         auto loweredRefType = mlir::cast<util::RefType>(typeConverter->convertType(wrappedType));
         mlir::Value hostState = rewriter.create<util::AllocaOp>(loc, loweredRefType, mlir::Value());
         mlir::Block* initBlock = &createKernelLocalOp.getInitFn().front().getOperations().front().getRegion(0).front();
         EntryStorageHelper storageHelper(createKernelLocalOp, simpleStateType.getMembers(), false, typeConverter);
         rewriter.inlineBlock<tuples::ReturnOpAdaptor>(initBlock, {}, [&](tuples::ReturnOpAdaptor returnOpAdaptor) {
            storageHelper.storeOrderedValues(hostState, returnOpAdaptor.getResults(), rewriter, loc);
         });
         mlir::Value hostStateI8 = rewriter.create<util::GenericMemrefCastOp>(loc, rewriter.getI8PtrType(), hostState);
         mlir::Value firstState = rewriter.create<util::ArrayElementPtrOp>(loc, rewriter.getI8PtrType(), arrayPtr, rewriter.create<arith::AddIOp>(loc, headerBytes, markerBytes));
         rt::DeviceMemoryFuncs::fillKernelLocalSlots(rewriter, loc)({firstState, fullSlot, numSlots, hostStateI8, stateSize});
      }

      rewriter.replaceOp(createKernelLocalOp, arrayPtr);
      return mlir::success();
   }
};

// The per-step variant: a create_kernel_local INSIDE a GPU step, whose array lives for that one
// step (allocated and freed in the step wrapper and passed to the kernel as leading arguments, see
// SubOpRewriter::stepKernelLocals). ParallelizeGPUPass creates every kernel-local in a CPU step
// (the persistent variant above, CreateKernelLocalOpLoweringCPU), so no current plan reaches this
// pattern; it stays registered for plans that create one in a GPU step.
class CreateKernelLocalOpLoweringGPU : public SubOpConversionPattern<subop::CreateKernelLocalOp> {
   public:
   using SubOpConversionPattern<subop::CreateKernelLocalOp>::SubOpConversionPattern;
   /* Kernel local means:
            Wrapper: allocate arg2(blocks) * arg3(threads) * sizeof(state) bytes on GPU, pass this pointer to kernel.
            Kernel: calculate state index for a thread (depends on locality level) and use it to get state from the passed pointer.
                    initialize this state (depending on locality level).
      */
   LogicalResult matchAndRewrite(subop::CreateKernelLocalOp createKernelLocalOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      static uint32_t idCounter{0};
      auto loc = createKernelLocalOp->getLoc();
      auto* ctxt = rewriter.getContext();

      mlir::func::FuncOp gpuStepWrapperFuncOp = rewriter.getGPUStepWrapper();
      mlir::Value gridDimX = gpuStepWrapperFuncOp.front().getArgument(3); // num blocks
      mlir::Value blockDimX = gpuStepWrapperFuncOp.front().getArgument(4); // num threads in a block
      mlir::Value devicePtr;

      mlir::Type wrappedReturnType = createKernelLocalOp.getRes().getType().getWrapped();
      util::RefType wrappedReturnLoweredRefType = mlir::cast<util::RefType>(typeConverter->convertType(wrappedReturnType));

      auto gpuModule = rewriter.getGPUModule();

      // [InitFn]
      mlir::func::FuncOp initStateFuncOp;
      rewriter.atStartOf(gpuModule.getBody(), [&](SubOpRewriter& rewriter) {
         initStateFuncOp = rewriter.create<mlir::func::FuncOp>(loc, "kernel_local_init_" + std::to_string(idCounter++), mlir::FunctionType::get(ctxt, TypeRange({rewriter.getI8PtrType()}), {}));
      });
      auto* initStateFuncBody = new Block;
      mlir::Value initStateFuncBodyArg = initStateFuncBody->addArgument(rewriter.getI8PtrType(), loc);
      initStateFuncOp.getBody().push_back(initStateFuncBody);
      // initFn wraps state creation ops, its first block's first op is the state creation with an init region, first block of the region is the initialization itself
      rewriter.atStartOf(initStateFuncBody, [&](SubOpRewriter& rewriter) {
         if (!createKernelLocalOp.getInitFn().empty()) {
            if (auto simpleStateType = mlir::dyn_cast<subop::SimpleStateType>(wrappedReturnType)) {
               mlir::Block* initBlock = &createKernelLocalOp.getInitFn().front().getOperations().front().getRegion(0).front();
               auto ref = rewriter.create<util::GenericMemrefCastOp>(loc, wrappedReturnLoweredRefType, initStateFuncBodyArg); // i8* -> ref<tuple<values>>
               EntryStorageHelper storageHelper(createKernelLocalOp, simpleStateType.getMembers(), false, typeConverter);
               rewriter.inlineBlock<tuples::ReturnOpAdaptor>(initBlock, {}, [&](tuples::ReturnOpAdaptor returnOpAdaptor) {
                  storageHelper.storeOrderedValues(ref, returnOpAdaptor.getResults(), rewriter, loc);
               });
            } else if (auto growingBufferType = mlir::dyn_cast<subop::BufferType>(wrappedReturnType)) {
               mlir::Block* initBlock = &createKernelLocalOp.getInitFn().front();
               mlir::func::FuncOp initByPtrDeviceFunc = deviceFns(rewriter).GrowingBufferConstruct();
               auto createOp = mlir::cast<subop::GenericCreateOp>(initBlock->getOperations().front());
               auto bufferType = mlir::cast<subop::BufferType>(createOp.getType());
               EntryStorageHelper storageHelper(createKernelLocalOp, bufferType.getMembers(), false, typeConverter);
               auto elementType = storageHelper.getStorageType();
               Value initialCapacity = rewriter.create<arith::ConstantIndexOp>(loc, kDefaultBufferCapacity);
               Value typeSize = rewriter.create<util::SizeOfOp>(loc, rewriter.getIndexType(), elementType);
               Value typeSizeAsI32 = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getI32Type(), typeSize);
               Value initialCapacityAsI32 = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getI32Type(), initialCapacity);
               rewriter.create<mlir::func::CallOp>(loc, initByPtrDeviceFunc, mlir::ValueRange{initStateFuncBodyArg, initialCapacityAsI32, typeSizeAsI32});
            } else if (auto htFragmentType = mlir::dyn_cast<subop::PreAggrHtFragmentType>(wrappedReturnType)) {
               mlir::Block* initBlock = &createKernelLocalOp.getInitFn().front();
               // 3-arg: (state, typeSize, nSlots) -- matches the runtime ctor (the global dedup
               // directory is sized by nSlots = gpuPreAggrCacheSlots()).
               mlir::func::FuncOp initByPtrDeviceFunc = deviceFns(rewriter).PreAggregationHTFragConstruct();
               auto createOp = mlir::cast<subop::GenericCreateOp>(initBlock->getOperations().front());
               auto fragType = mlir::cast<subop::PreAggrHtFragmentType>(createOp.getType());
               auto typeSize = rewriter.create<util::SizeOfOp>(loc, rewriter.getIndexType(), getHtEntryType(fragType, *typeConverter));
               mlir::Value typeSizeAsI32 = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getI32Type(), typeSize);
               mlir::Value nSlotsAsI32 = rewriter.create<mlir::arith::ConstantIntOp>(loc, gpuPreAggrCacheSlots(), 32);
               rewriter.create<mlir::func::CallOp>(loc, initByPtrDeviceFunc, mlir::ValueRange{initStateFuncBodyArg, typeSizeAsI32, nSlotsAsI32});
            } else {
               llvm::dbgs() << "Unknown type " << wrappedReturnType << "\n";
               assert(0 && "Can't handle this type");
            }
            rewriter.create<mlir::func::ReturnOp>(loc);
         }
      });

      // [Wrapper] : allocate enough states
      rewriter.atStartOf(&gpuStepWrapperFuncOp.front(), [&](SubOpRewriter& rewriter) {
         mlir::Value stateSize = kernelLocalStateSize(rewriter, loc, wrappedReturnType, typeConverter);
         mlir::Value numStates;
         auto localityLvl = createKernelLocalOp.getLocality();
         if (localityLvl == subop::KernelLocalityLvl::thread) {
            numStates = rewriter.create<mlir::arith::MulIOp>(loc, gridDimX, blockDimX);
         } else if (localityLvl == subop::KernelLocalityLvl::warp) {
            mlir::Value warpSize = rewriter.create<arith::ConstantOp>(loc, rewriter.getIntegerAttr(rewriter.getI32Type(), 32));
            mlir::Value atLeastStates = rewriter.create<arith::ConstantOp>(loc, rewriter.getIntegerAttr(rewriter.getI32Type(), 1));
            numStates = rewriter.create<mlir::arith::MulIOp>(loc, gridDimX, blockDimX);
            numStates = rewriter.create<mlir::arith::DivUIOp>(loc, numStates, warpSize);
            numStates = rewriter.create<mlir::arith::MaxUIOp>(loc, numStates, atLeastStates); // e.g., one-thread debugging won't use one whole warp
         } else if (localityLvl == subop::KernelLocalityLvl::thread_block) {
            numStates = gridDimX;
         } else {
            assert(0 && "Unknown kernel locality level");
         }
         // In 64 bits (the runtime takes a 64-bit size); unsigned, a plain conversion would sign-extend.
         numStates = rewriter.create<mlir::arith::IndexCastUIOp>(loc, rewriter.getIndexType(), numStates);
         mlir::Value allocSize = rewriter.create<mlir::arith::MulIOp>(loc, numStates, stateSize);
         devicePtr = rt::DeviceMemoryFuncs::getPtrForArray(rewriter, loc)({allocSize})[0];
         mlir::Value deviceLLVMPtr = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, rewriter.getLLVMPtrType(), devicePtr).getResult(0);
         rewriter.stepKernelLocals.deviceArrays.push_back(deviceLLVMPtr); // will be used later to create kernel call
      });
      {
         // Free kernel local after kernel call (end of wrapper)
         assert(devicePtr && "We expect a valid device ptr to kernel locals");
         mlir::OpBuilder::InsertionGuard guard(rewriter.operator mlir::OpBuilder&());
         rewriter.operator mlir::OpBuilder&().setInsertionPoint(&gpuStepWrapperFuncOp.front().back());
         auto op = util::FunctionHelper::call(rewriter, loc, rt::DeviceMemoryFuncs::freePtrForArray, {devicePtr});
         if (!rewriter.stepKernelLocals.firstFreeInWrapper) {
            rewriter.stepKernelLocals.firstFreeInWrapper = op;
         }
      }

      // [Kernel] : find the state by index, initialize on an approprieate locality level
      mlir::Block* kernelBody = rewriter.getGPUKernelBody();
      auto kernelLocalArrayLLVMPtr = kernelBody->addArgument(rewriter.getLLVMPtrType(), loc);
      mlir::Value threadStateRef;
      rewriter.atStartOf(kernelBody, [&](SubOpRewriter& rewriter) { // Each thread must know its state
         mlir::Value kernelLocalArrayI8Ref = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, rewriter.getI8PtrType(), kernelLocalArrayLLVMPtr).getResult(0);
         mlir::Value blockIdxX = rewriter.create<mlir::gpu::BlockIdOp>(loc, mlir::gpu::Dimension::x);
         mlir::Value threadIdxGlobal = rewriter.create<mlir::gpu::GlobalIdOp>(loc, mlir::gpu::Dimension::x);
         mlir::Value stateSize = kernelLocalStateSize(rewriter, loc, wrappedReturnType, typeConverter);

         mlir::Value stateIdx;
         auto localityLvl = createKernelLocalOp.getLocality();
         if (localityLvl == subop::KernelLocalityLvl::thread) {
            stateIdx = threadIdxGlobal;
         } else if (localityLvl == subop::KernelLocalityLvl::warp) {
            mlir::Value warpSize = rewriter.create<arith::ConstantIndexOp>(loc, kGpuWarpSize);
            stateIdx = rewriter.create<mlir::arith::DivUIOp>(loc, threadIdxGlobal, warpSize);
         } else if (localityLvl == subop::KernelLocalityLvl::thread_block) {
            stateIdx = blockIdxX;
         } else {
            assert(0 && "Unknown kernel locality level");
         }
         mlir::Value stateOffset = rewriter.create<mlir::arith::MulIOp>(loc, stateSize, stateIdx);
         mlir::Value stateI8Ptr = rewriter.create<util::ArrayElementPtrOp>(loc, rewriter.getI8PtrType(), kernelLocalArrayI8Ref, stateOffset);
         threadStateRef = rewriter.create<util::GenericMemrefCastOp>(loc, wrappedReturnLoweredRefType, stateI8Ptr);
         // Worker for initialization performs initialization
         // We should wrap initialization (locality levels other than "thread" should have this condition, so that only one worker does init)
         if (localityLvl != subop::KernelLocalityLvl::thread) {
            // Determine worker for initialization : it is the first of warp lanes/block threads
            mlir::Value initilizeWorkerId = rewriter.create<arith::ConstantOp>(loc, rewriter.getIntegerAttr(rewriter.getIndexType(), 0));
            mlir::Value currentWorkerId;
            if (localityLvl == subop::KernelLocalityLvl::warp) {
               currentWorkerId = rewriter.create<mlir::gpu::LaneIdOp>(loc, rewriter.getIntegerAttr(rewriter.getIndexType(), kGpuWarpSize));
            } else if (localityLvl == subop::KernelLocalityLvl::thread_block) {
               currentWorkerId = rewriter.create<mlir::gpu::ThreadIdOp>(loc, mlir::gpu::Dimension::x);
            }
            mlir::Value isInitilizeWorker = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, initilizeWorkerId, currentWorkerId);
            rewriter.create<mlir::scf::IfOp>(
               loc, isInitilizeWorker, [&](mlir::OpBuilder& builder1, mlir::Location loc) {
                  builder1.create<mlir::func::CallOp>(loc, initStateFuncOp, ValueRange{stateI8Ptr});
                  builder1.create<mlir::scf::YieldOp>(loc);
               });
         } else {
            rewriter.create<mlir::func::CallOp>(loc, initStateFuncOp, ValueRange{stateI8Ptr});
         }

         // Locality level workers wait until the worker for initialization completes
         if (localityLvl == subop::KernelLocalityLvl::warp) { // __syncwarp();
            mlir::func::FuncOp syncWarpFuncOp = deviceFns(rewriter).syncWarp();
            rewriter.create<mlir::func::CallOp>(loc, syncWarpFuncOp, mlir::ValueRange{}); // GPU dialect does not have an op for warp sync
         } else if (localityLvl == subop::KernelLocalityLvl::thread_block) { // __syncthreads();
            rewriter.create<mlir::gpu::BarrierOp>(loc);
         }
      });
      rewriter.replaceOp(createKernelLocalOp, threadStateRef);
      return mlir::success();
   }
};

void populateKernelLocalPatternsCPU(PatternRegistrar& patterns) {
   //persistent kernel-local handle (slot array) creation
   patterns.add<CreateKernelLocalOpLoweringCPU>();
   patterns.add<CreateThreadLocalLowering>();
}
void populateKernelLocalPatternsGPU(PatternRegistrar& patterns) {
   patterns.add<CreateThreadLocalLowering>();
   patterns.add<CreateKernelLocalOpLoweringGPU>();
   patterns.add<MergeIntoOpLoweringGPU>();
   patterns.add<MergeOneToOneOpLoweringGPU>();
}

} // namespace lingodb::compiler::subop_to_cf
