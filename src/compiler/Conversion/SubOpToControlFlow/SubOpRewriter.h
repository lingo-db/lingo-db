// The SubOp rewriter: a custom, single-walk pattern driver for the lowering.
#pragma once
#include "EntryStorageHelper.h"
#include "PatternBase.h"
#include "QueryLoweringState.h"

namespace lingodb::compiler::subop_to_cf {
struct InFlightTupleStream {
   subop::InFlightOp inFlightOp;
   ColumnMapping columnMapping;
};
struct BufferingInfo {
   subop::BufferingOp buffering;
   mlir::Type itemType;
   mlir::Value bufferNum; // i32 index of the buffering: its per-warp fill level is warpBufferOffsetLoad/Store(bufferNum)
   mlir::Value offsetRegPtr;
   mlir::Value hasMaterializedPtr;
   mlir::Value bufferPtr;
   mlir::Value limit;
};

class SubOpRewriter {
   PatternList& patternList;
   QueryLoweringState& queryState;
   mlir::OpBuilder builder;
   llvm::SmallVector<mlir::IRMapping> valueMapping;
   llvm::DenseMap<mlir::Value, InFlightTupleStream> inFlightTupleStreams;
   llvm::SmallVector<mlir::Operation*> toErase;
   llvm::DenseSet<mlir::Operation*> isErased;
   llvm::SmallVector<mlir::Operation*> toRewrite;
   mlir::Operation* currentStreamLoc = nullptr;

   mlir::gpu::GPUModuleOp gpuModule; // container for device funcs
   mlir::gpu::GPUFuncOp gpuStepKernel; // contains execution step code
   mlir::Block* kernelBlock{nullptr}; // aggregate arguments to later create kernel from it.
   mlir::func::FuncOp gpuStepWrapper; // callback passed to runtime

   struct ExecutionStepContext {
      subop::ExecutionStepOp executionStep;
      mlir::IRMapping& outerMapping;
   };
   std::stack<ExecutionStepContext> executionStepContexts;

   util::RefType barePtrType;

   public:
   // In-kernel segment-tree views (window frames on the GPU): CreateSegmentTreeViewLowering
   // (writer) registers the compiled init/combine device functions, keyed by the lowered
   // source-view value; LookupSegmentTreeViewLowering (reader) evaluates the frame with a naive
   // per-thread loop. Both in Patterns/Views.cpp.
   struct InKernelSegmentTree {
      mlir::func::FuncOp initialFn;
      mlir::func::FuncOp combineFn;
      mlir::Type sourceElementType;
      mlir::Type viewElementType;
   };
   llvm::DenseMap<mlir::Value, InKernelSegmentTree> inKernelSegmentTrees;

   // ---------------------------------------------------------------------------------------
   // Scheduling of the code currently being emitted. Set by the pattern that opens such a
   // region for the patterns lowered inside it, and restored when it closes.
   // ---------------------------------------------------------------------------------------
   // True while NestedMapLowering inlines a nested per-group pipeline: lanes then run
   // DIVERGENT per-group loops, so warp-collective machinery must not be emitted (the ops
   // themselves are detached during that inlining, so a getParentOfType test cannot work).
   bool inNestedMapBody{false};
   SubOpRewriter(PatternList& patternList, QueryLoweringState& queryState, subop::ExecutionStepOp executionStep, mlir::IRMapping& outerMapping) : patternList(patternList), queryState(queryState), builder(executionStep), executionStepContexts{} {
      valueMapping.push_back(mlir::IRMapping());
      executionStepContexts.push({executionStep, outerMapping});
      barePtrType = util::RefType::get(getContext(), builder.getI8Type());
   }
   // Lock token for combining into a PreAggrHTFragment entry, KEYED BY THE LOOKUP'S REF
   // COLUMN. A single mutable field leaked the token to reduces over OTHER states lowered
   // later in the same step: with several aggregation targets on one stream (e.g. the
   // simple-state sums next to a count(distinct) map, TPC-DS q16/q94) the sums' reduce
   // picked up the map lookup's token whose SSA values are only defined further down the
   // block ("operand does not dominate this use"). The token is an opaque i64 (a directory
   // position or a scratch lock token) that tryLockPreAggrHTEntry/unlockPreAggrHTEntry resolve.
   // Pattern-to-pattern channels: within one step, some patterns hand data to the patterns that
   // lower their consumers. Each channel names its writer and readers; all live for one step.
   //
   // Pre-aggregation entry lock: LookupPreAggrHtFragment (writer, Patterns/PreAggregationLookup.cpp)
   // -> ReduceOpLowering / LockLowering (readers, Patterns/ReduceLock.cpp).
   struct PreAggrLockChannel {
      llvm::DenseMap<tuples::Column*, mlir::Value> entryLockPositions;
   } preAggrLock;

   // Scan kernel -> warp buffering: ScanRefsTableLoweringGPU (writer, Patterns/Table.cpp) records
   // the per-warp buffers and the kernel's scan position; BufferingLowering (Patterns/Buffering.cpp)
   // stages tuples into them and the scan drains them.
   struct ScanKernelChannel {
      llvm::SmallVector<BufferingInfo> bufferingInfos;
      mlir::Block* baseBlock = nullptr; // body of the scan's per-row loop
      mlir::Value rowIdx; // current row index within the scanned batch
   } scanKernel;

   // Sorted-view scan -> result materialization: ScanRefsSortedViewLoweringGPU (writer,
   // Patterns/SortedView.cpp) -> MaterializeTableLowering (reader, Patterns/ResultTable.cpp).
   struct SortedViewEmitChannel {
      // Parallel order-preserving materialize: set right before driving the (deferred)
      // materialize; the materialize writes into the per-warp builder (warp = threadIdx.x/32)
      // and clears it again.
      bool parallelMaterialize = false;
      // Row-indexed result tables: the sorted position of the row being emitted, set together with
      // the deferred materialize when it writes the row at that index (see feedsResultTableOneToOne).
      mlir::Value rowIndex;
   } sortedViewEmit;

   // Join probe: LookupOpenAddresingMultiMapLowering (writer, Patterns/OAMultiMap.cpp) -> ScanListOALowering
   // (reader, same file). The lookup carries the key-equality region, the scan of its match list
   // inlines it per probed slot. The scan only sees the list value, so the channel is keyed by the
   // list type, which is the type of the lookup's ref column and names the probed state.
   struct OAProbeChannel {
      llvm::DenseMap<mlir::Type, mlir::Block*> keyEq;
   } oaProbe;

   // Kernel-local arrays of this step (empty in current plans, see CreateKernelLocalOpLoweringGPU):
   // CreateKernelLocalOpLoweringGPU (writer, Patterns/KernelLocal.cpp) allocates each array in the
   // step wrapper and frees it at the wrapper's end; every scan that launches the step's kernel
   // (readers) passes the arrays as the leading kernel arguments and inserts the launch before the
   // first free.
   struct StepKernelLocals {
      std::vector<mlir::Value> deviceArrays; // leading kernel launch arguments, in order
      mlir::Operation* firstFreeInWrapper = nullptr; // launch insertion point
   } stepKernelLocals;

   mlir::gpu::GPUFuncOp finalizeGPUKernel();
   void setGPUModule(mlir::gpu::GPUModuleOp newGPUModule) {
      assert(!gpuModule && "We expect only one gpu module for a rewriter!");
      gpuModule = newGPUModule;
   }
   void setGPUStepWrapper(mlir::func::FuncOp wrapper) {
      assert(!gpuStepWrapper && "We expect only one wrapper per step for a rewriter!");
      gpuStepWrapper = wrapper;
   }
   void setGPUKernelBody(mlir::Block* block) {
      assert(!kernelBlock && "We expect only one block per step for a rewriter!");
      kernelBlock = block;
   }
   auto getGPUKernelFunc() {
      assert(gpuStepKernel && "GPU kernel func must be valid!");
      return gpuStepKernel;
   }
   // True once this step's kernel has been finalized (a primary scan already built it). A second
   // scan in the same step (e.g. a nested scan over an EXISTS-marker simple_state) must NOT build
   // another kernel -- finalizeGPUKernel would move the single kernelBlock out of the first kernel.
   bool isKernelFinalized() { return gpuStepKernel != nullptr; }
   auto getGPUKernelBody() {
      assert(kernelBlock && "GPU module must be valid!");
      return kernelBlock;
   }
   auto getGPUModule() { return gpuModule; }
   // True while lowering a GPU execution step. The tuple-stream consumers of such a step emit into
   // its kernel, so a pattern shared by both targets picks its device variant with this. A pattern
   // that is reached on both sides of the kernel boundary within a GPU step (host code in the
   // wrapper, nested scans) must test emitsDeviceCode() instead.
   bool inGPUStep() { return static_cast<bool>(gpuModule); }
   // True iff code created at the current insertion point runs ON THE DEVICE. The kernel body
   // is a detached block until finalizeGPUKernel, so "not nested in any func::FuncOp" plus a
   // present gpu.module means kernel code; host code (main, the step wrapper, host callbacks)
   // is always nested in a func::FuncOp. NOTE: test the INSERTION POINT, not the subop being
   // rewritten -- consumer subops still sit in the (host-side) execution-step region while
   // their generated code lands in the kernel.
   bool emitsDeviceCode();
   auto getGPUStepWrapper() {
      assert(gpuStepWrapper && "GPU wrapper must be valid!");
      return gpuStepWrapper;
   }

   // Get-or-create a private external device-function declaration in the (shared) gpu.module.
   // Needed because several merge/create steps share one module and would otherwise redefine
   // fixed-name runtime declarations (mergeThreadToGlobal, GrowingBufferConstruct, ...).
   mlir::func::FuncOp getOrCreatePrivateDeviceFunc(mlir::gpu::GPUModuleOp gpuModule, llvm::StringRef name, mlir::FunctionType type);

   // Where the step wrapper launches the step's kernel, and the wrapper's launch arguments.
   // Wrapper signature: (batches, numBatches, context, gridDimX, blockDimX, stream).
   struct GPUStepLaunch {
      mlir::func::FuncOp wrapper;
      mlir::Value contextPtr; // wrapper arg 2 as an LLVM pointer kernel argument
      mlir::Value gridDimX, blockDimX; // wrapper args 3 and 4, as index
      mlir::Value stream; // wrapper arg 5, as a !gpu.async.token
      mlir::Value one; // index 1, for the unused y and z dimensions
      std::vector<mlir::Value> kernelArgs; // the step's kernel-local arrays; the kernel's own arguments follow
   };
   // Runs `fn` in the step wrapper, before the first kernel-local free (or the terminator).
   void atGPUStepLaunch(mlir::Location loc, const std::function<void(GPUStepLaunch&)>& fn);
   // Launches `kernel` on `stream` and waits for it, timed as `timerName` (LINGODB_KERNEL_TIMES).
   // `cooperative`: the kernel synchronizes the whole grid (grid.sync()), so the runtime's
   // cooperative launch is switched on for this one launch; its grid must fit the device at once.
   void launchGPUKernelAndWait(mlir::Location loc, mlir::gpu::GPUFuncOp kernel, llvm::StringRef timerName, mlir::gpu::KernelDim3 grid, mlir::gpu::KernelDim3 block, int32_t dynamicSharedMemBytes, mlir::ValueRange args, mlir::Value stream, bool cooperative = false);

   auto getIndexType() { return builder.getIndexType(); }
   auto setInsertionPointAfter(mlir::Operation* op) { return builder.setInsertionPointAfter(op); }
   auto getIntegerAttr(mlir::Type t, int64_t v) { return builder.getIntegerAttr(t, v); }
   auto getNamedAttr(llvm::StringRef s, mlir::Attribute v) { return builder.getNamedAttr(s, v); }
   auto getArrayAttr(llvm::ArrayRef<mlir::Attribute> v) { return builder.getArrayAttr(v); }
   auto getDictionaryAttr(llvm::ArrayRef<mlir::NamedAttribute> v) { return builder.getDictionaryAttr(v); }
   auto getI8Type() { return builder.getI8Type(); }
   auto getI1Type() { return builder.getI1Type(); }
   auto getI64Type() { return builder.getI64Type(); }
   auto getI32Type() { return builder.getI32Type(); }
   auto getLLVMPtrType() { return mlir::LLVM::LLVMPointerType::get(getContext()); }
   auto getI8PtrType() { return util::RefType::get(getI8Type()); }
   auto getStringAttr(const Twine& bytes) { return builder.getStringAttr(bytes); }
   auto getPtrType() { return barePtrType; }
   std::vector<mlir::Type> getExecutionStepParamTypes(subop::ExecutionStepOp& executionStep, mlir::IRMapping& outerMapping, mlir::Value exclude = {}) {
      std::vector<mlir::Type> types;
      for (auto [param, arg, isThreadLocal] : llvm::zip(executionStep.getInputs(), executionStep.getSubOps().front().getArguments(), executionStep.getIsThreadLocal())) {
         if (exclude && arg == exclude && arg.hasOneUse()) continue;
         mlir::Value input = outerMapping.lookup(param);
         types.push_back(input.getType());
      }
      return types;
   }
   mlir::Value storeStepRequirements(mlir::Value exclude = {});
   // Stores the step's inputs into a context tuple on the host and sends it to the device; returns
   // the device tuple. `extras` are appended after the step's inputs, so a kernel can read values
   // the host prepared for it (a pre-allocated output buffer, a work-stealing counter) from its
   // context: at the tuple indices getNumStepParams() + 0, +1, ... of the tuple type
   // getStepParamsTupleTypeWithExtras gives.
   mlir::Value storeStepRequirementsGPU(llvm::ArrayRef<mlir::Value> extras = {});
   size_t getNumStepParams();
   mlir::TupleType getStepParamsTupleTypeWithExtras(llvm::ArrayRef<mlir::Type> extraTypes);

   // The skeleton of a GPU step whose kernel one pattern builds, in the order a pattern uses it:
   //   rewriter.inGPUKernelBody([&](SubOpRewriter& rewriter) {
   //      rewriter.loadGPUStepContext(loc, typeConverter);
   //      ... the kernel's body, e.g. a loop that replaceTupleStream()s per row ...
   //   });
   //   rewriter.finalizeAndLaunchGPUKernel(loc);
   //   mlir::Value context = rewriter.storeGPUStepContext(loc);
   //   ... stream, grid and block dims ...
   //   rewriter.callGPUStepWrapper(loc, context, grid, block, stream);
   //
   // Runs `fn` with the insertion point at the end of the step's (not yet finalized) kernel body.
   template <class Fn>
   void inGPUKernelBody(const Fn& fn) {
      mlir::OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPoint(&getGPUKernelBody()->back());
      fn(*this);
   }
   // In the kernel body: appends the kernel's context argument and loads the step's inputs from it
   // (loadStepRequirements, which also resolves this worker's kernel-local slots). Returns the
   // context as an i8 ref, for a kernel that reads extras from it.
   mlir::Value loadGPUStepContext(mlir::Location loc, mlir::TypeConverter* typeConverter);
   // Finalizes the step's kernel and emits its launch into the step wrapper, with the grid and block
   // dims and on the stream the wrapper is called with. The kernel is launched with the step's
   // kernel-local arrays followed by its own arguments: the step context alone, or what `ownArgs`
   // returns (called at the launch, so it can create the values there).
   void finalizeAndLaunchGPUKernel(mlir::Location loc, int32_t dynamicSharedMemBytes = 0, const std::function<std::vector<mlir::Value>(GPUStepLaunch&)>& ownArgs = {});
   // storeStepRequirementsGPU as the i8 ref the step wrapper takes.
   mlir::Value storeGPUStepContext(mlir::Location loc, llvm::ArrayRef<mlir::Value> extras = {});
   // Calls the step wrapper for a kernel that reads no batches: (null, 0, context, gridDimX,
   // blockDimX, stream), all dims i32 and -1 for auto-sized. `cooperative` switches the cooperative
   // launch (a kernel that synchronizes the grid) on around the call.
   void callGPUStepWrapper(mlir::Location loc, mlir::Value context, mlir::Value gridDimX, mlir::Value blockDimX, mlir::Value stream, bool cooperative = false);
   // Host code: the i32 at the device address `devicePtr` (an i8 ref), copied back synchronously.
   mlir::Value readI32FromDevice(mlir::Location loc, mlir::Value devicePtr);
   // Switches the runtime's cooperative launch on or off for the launches that follow on this thread.
   void setCooperativeLaunch(mlir::Location loc, bool on);
   void cleanup();
   class Guard {
      SubOpRewriter& rewriter;

      public:
      Guard(SubOpRewriter& rewriter) : rewriter(rewriter) {
         rewriter.valueMapping.push_back(mlir::IRMapping());
      }
      ~Guard() {
         rewriter.valueMapping.pop_back();
      }
   };
   Guard loadStepRequirements(mlir::Value contextPtr, mlir::TypeConverter* typeConverter, mlir::Value exclude = {});
   class NestingGuard {
      SubOpRewriter& rewriter;

      public:
      NestingGuard(SubOpRewriter& rewriter, mlir::IRMapping& outerMapping, subop::ExecutionStepOp executionStepOp) : rewriter(rewriter) {
         rewriter.executionStepContexts.push({executionStepOp, outerMapping});
      }
      ~NestingGuard() {
         rewriter.executionStepContexts.pop();
      }
   };
   NestingGuard nest(mlir::IRMapping& outerMapping, subop::ExecutionStepOp executionStepOp) {
      return NestingGuard(*this, outerMapping, executionStepOp);
   }
   mlir::Value getMapped(mlir::Value v);
   template <class Fn>
   void atStartOf(mlir::Block* block, const Fn& fn) {
      mlir::OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(block);
      return fn(*this);
   }

   template <typename OpTy, typename... Args>
   OpTy create(Location location, Args&&... args) {
      OpTy res = builder.create<OpTy>(location, std::forward<Args>(args)...);
      if (res->getDialect()->getNamespace() == "subop" || mlir::isa<mlir::UnrealizedConversionCastOp>(res.getOperation())) {
         toRewrite.push_back(res.getOperation());
      }
      return res;
   }
   template <typename OpTy, typename... Args>
   void createOrFold(llvm::SmallVector<Value>& results, Location location, Args&&... args) {
      OpTy res = builder.create<OpTy>(location, std::forward<Args>(args)...);
      if (succeeded(builder.tryFold(res, results))) {
         // If folding was successful, we don't need to rewrite the operation.
         res->erase();
         return;
      }
      ResultRange opResults = res->getResults();
      results.assign(opResults.begin(), opResults.end());
      if (res->getDialect()->getNamespace() == "subop" || mlir::isa<mlir::UnrealizedConversionCastOp>(res.getOperation())) {
         toRewrite.push_back(res.getOperation());
      }
   }
   void registerOpInserted(mlir::Operation* op);
   template <typename OpTy, typename... Args>
   OpTy replaceOpWithNewOp(mlir::Operation* op, Args&&... args) {
      auto res = create<OpTy>(op->getLoc(), std::forward<Args>(args)...);
      replaceOp(op, res->getResults());
      return res;
   }
   void eraseOp(Operation* op);
   void replaceOp(Operation* op, ValueRange newValues);
   mlir::Block* cloneBlock(mlir::Block* block, IRMapping& mapping);
   void map(mlir::Value v, mlir::Value mapped) {
      valueMapping[0].map(v, mapped);
   }
   mlir::Operation* clone(mlir::Operation* op, IRMapping& mapping);
   InFlightTupleStream getTupleStream(mlir::Value v) {
      return inFlightTupleStreams[v];
   }
   subop::InFlightOp createInFlight(ColumnMapping mapping);
   void replaceTupleStream(mlir::Value tupleStream, ColumnMapping& mapping);

   template <class AdaptorType>
   void inlineBlock(mlir::Block* block, mlir::ValueRange values, const std::function<void(AdaptorType)> processTerminator) {
      for (auto z : llvm::zip(block->getArguments(), values)) {
         std::get<0>(z).replaceAllUsesWith(std::get<1>(z));
      }
      llvm::SmallVector<mlir::Operation*> toInsert;
      mlir::Operation* terminator;
      for (auto& op : block->getOperations()) {
         if (&op != block->getTerminator()) {
            toInsert.push_back(&op);
         } else {
            terminator = &op;
            break;
         }
      }
      for (auto* op : toInsert) {
         op->remove();
         llvm::SmallVector<mlir::Value> res;
         if (builder.tryFold(op, res).succeeded()) {
            op->replaceAllUsesWith(res);
            eraseOp(op);
         } else {
            builder.insert(op);
            registerOpInserted(op);
         }
      }
      llvm::SmallVector<mlir::Value> adaptorVals;
      for (auto operand : terminator->getOperands()) {
         adaptorVals.push_back(getMapped(operand));
      }
      AdaptorType adaptor(adaptorVals);
      processTerminator(adaptor);
      terminator->remove();
      eraseOp(terminator);
   }

   mlir::MLIRContext* getContext() {
      return builder.getContext();
   }
   QueryLoweringState& getQueryState() { return queryState; }
   operator mlir::OpBuilder&() { return builder; }

   void rewrite(mlir::Operation* op, mlir::Operation* before = nullptr);

   bool shouldRewrite(mlir::Operation* op);
   void insert(mlir::Operation* op) {
      builder.insert(op);
      registerOpInserted(op);
   }
   void insertAndRewrite(mlir::Operation* op);

   mlir::Operation* getCurrentStreamLoc() {
      return currentStreamLoc;
   }
   template <class Fn>
   mlir::LogicalResult implementStreamConsumer(mlir::Value stream, const Fn& impl) {
      auto& streamInfo = inFlightTupleStreams[stream];
      ColumnMapping mapping;
      if (stream.hasOneUse()) {
         mapping = std::move(streamInfo.columnMapping);
      } else {
         mapping = streamInfo.columnMapping;
      }

      mlir::OpBuilder::InsertionGuard guard(builder);
      currentStreamLoc = streamInfo.inFlightOp.getOperation();
      builder.setInsertionPoint(streamInfo.inFlightOp);
      mlir::LogicalResult res = impl(*this, mapping);
      currentStreamLoc = nullptr;
      return res;
   }
};
} // namespace lingodb::compiler::subop_to_cf
