// The typed pattern base classes the lowering patterns derive from.
#pragma once
#include "SubOpRewriter.h"

namespace lingodb::compiler::subop_to_cf {
template <class OpT>
class SubOpConversionPattern : public AbstractSubOpConversionPattern {
   public:
   using OpAdaptor = typename OpT::Adaptor;
   SubOpConversionPattern(TypeConverter& typeConverter, MLIRContext* context,
                          PatternBenefit benefit = 1)
      : AbstractSubOpConversionPattern(&typeConverter, OperationName(OpT::getOperationName(), context), benefit,
                                       context) {}
   LogicalResult matchAndRewrite(mlir::Operation* op, SubOpRewriter& rewriter) override {
      llvm::SmallVector<mlir::Value> newOperands;
      for (auto operand : op->getOperands()) {
         newOperands.push_back(rewriter.getMapped(operand));
      }
      OpAdaptor adaptor(newOperands);
      return matchAndRewrite(mlir::cast<OpT>(op), adaptor, rewriter);
   }
   virtual LogicalResult matchAndRewrite(OpT op, OpAdaptor adaptor, SubOpRewriter& rewriter) const = 0;
   virtual ~SubOpConversionPattern() {};
};

template <class OpT, size_t B = 1>
class SubOpTupleStreamConsumerConversionPattern : public AbstractSubOpConversionPattern {
   public:
   using OpAdaptor = typename OpT::Adaptor;
   SubOpTupleStreamConsumerConversionPattern(TypeConverter& typeConverter, MLIRContext* context,
                                             PatternBenefit benefit = B)
      : AbstractSubOpConversionPattern(&typeConverter, OperationName(OpT::getOperationName(), context), benefit,
                                       context) {}
   LogicalResult matchAndRewrite(mlir::Operation* op, SubOpRewriter& rewriter) override {
      auto castedOp = mlir::cast<OpT>(op);

      // First check if the pattern matches before doing expensive work
      if (failed(match(castedOp))) {
         return failure();
      }

      auto stream = castedOp.getStream();
      return rewriter.implementStreamConsumer(stream, [&](SubOpRewriter& rewriter, ColumnMapping& mapping) {
         llvm::SmallVector<mlir::Value> newOperands;
         for (auto operand : op->getOperands()) {
            newOperands.push_back(rewriter.getMapped(operand));
         }
         OpAdaptor adaptor(newOperands);
         rewrite(castedOp, adaptor, rewriter, mapping);
         return success();
      });
   }
   virtual LogicalResult match(OpT op) const = 0;
   virtual void rewrite(OpT op, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const = 0;
   virtual ~SubOpTupleStreamConsumerConversionPattern() {};
};

// Registers patterns into one PatternList. The target a registration belongs to is carried by the
// NAME of the populate function doing it (...PatternsCPU / ...PatternsGPU), so each of those
// functions is a complete, read-top-to-bottom manifest of the pattern set that target uses.
class PatternRegistrar {
   PatternList& patterns;
   mlir::TypeConverter& typeConverter;
   mlir::MLIRContext* ctxt;

   public:
   PatternRegistrar(PatternList& patterns, mlir::TypeConverter& typeConverter, mlir::MLIRContext* ctxt) : patterns(patterns), typeConverter(typeConverter), ctxt(ctxt) {}
   template <class PatternT>
   void add() { patterns.insertPattern<PatternT>(typeConverter, ctxt); }
};

// One pair of pattern lists per file in Patterns/. A pattern used by both targets is listed in both.
//
// REGISTRATION ORDER IS LOAD-BEARING: SubOpRewriter::rewrite takes the FIRST pattern whose match
// succeeds. Most patterns discriminate on the state type they lower and so are mutually exclusive,
// but two things depend on the order within and across these lists:
//   - the catch-alls (they match unconditionally) must come last: DefaultGatherOpLowering and
//     ScatterOpLowering in TupleStream, ReduceOpLowering in ReduceLock. getCPUPatternList() and
//     getGPUPatternList() (SubOpToControlFlow.cpp) call the files in an order that guarantees this.
//   - in the GPU list of ContinuousView, ScanRefsContinuousViewLoweringGPU must stay ABOVE
//     ScanRefsContinuousViewLowering: both accept a ContinuousViewType scan, the GPU one refining
//     the other.
//   - in the GPU list of SortedView, SortLoweringGPUInKernel must stay ABOVE SortLoweringGPU: both
//     accept a create_sorted_view, the in-kernel one taking the per-partition (window) sorts.
// Whether every tuple of `stream` reaches one materialize into a result table, unfiltered: only
// gathers, maps and renamings in between. A sorted read-out then writes row i at index i.
bool feedsResultTableOneToOne(mlir::Value stream);
void populateResultTablePatternsCPU(PatternRegistrar& patterns);
void populateResultTablePatternsGPU(PatternRegistrar& patterns);
void populateSimpleStatePatternsCPU(PatternRegistrar& patterns);
void populateSimpleStatePatternsGPU(PatternRegistrar& patterns);
// Patterns/StateContextSwitch.cpp. State moves are host code, so there is no GPU list.
void populateStateContextSwitchPatternsCPU(PatternRegistrar& patterns);
void populateKernelLocalPatternsCPU(PatternRegistrar& patterns);
void populateKernelLocalPatternsGPU(PatternRegistrar& patterns);
void populateTablePatternsCPU(PatternRegistrar& patterns);
void populateTablePatternsGPU(PatternRegistrar& patterns);
void populateBufferPatternsCPU(PatternRegistrar& patterns);
void populateBufferPatternsGPU(PatternRegistrar& patterns);
void populateOAMultiMapPatternsCPU(PatternRegistrar& patterns);
void populateOAMultiMapPatternsGPU(PatternRegistrar& patterns);
void populateHashMapPatternsCPU(PatternRegistrar& patterns);
void populateHashMapPatternsGPU(PatternRegistrar& patterns);
void populateHashMultiMapPatternsCPU(PatternRegistrar& patterns);
void populateHashMultiMapPatternsGPU(PatternRegistrar& patterns);
void populateExternalHashIndexPatternsCPU(PatternRegistrar& patterns);
void populateExternalHashIndexPatternsGPU(PatternRegistrar& patterns);
void populateSortedViewPatternsCPU(PatternRegistrar& patterns);
void populateSortedViewPatternsGPU(PatternRegistrar& patterns);
void populateViewsPatternsCPU(PatternRegistrar& patterns);
void populateViewsPatternsGPU(PatternRegistrar& patterns);
void populateContinuousViewPatternsCPU(PatternRegistrar& patterns);
void populateContinuousViewPatternsGPU(PatternRegistrar& patterns);
void populateHeapPatternsCPU(PatternRegistrar& patterns);
void populateHeapPatternsGPU(PatternRegistrar& patterns);
void populatePreAggregationPatternsCPU(PatternRegistrar& patterns);
void populatePreAggregationPatternsGPU(PatternRegistrar& patterns);
// Patterns/PreAggregationLookup.cpp: the fragment lookup-or-insert of each target, registered by
// the PreAggregation list of that target.
void addPreAggrFragmentLookupPatternCPU(PatternRegistrar& patterns);
void addPreAggrFragmentLookupPatternGPU(PatternRegistrar& patterns);
void populateReducePatternsCPU(PatternRegistrar& patterns);
void populateReducePatternsGPU(PatternRegistrar& patterns);
void populateBufferingPatternsCPU(PatternRegistrar& patterns);
void populateBufferingPatternsGPU(PatternRegistrar& patterns);
void populateTupleStreamPatternsCPU(PatternRegistrar& patterns);
void populateTupleStreamPatternsGPU(PatternRegistrar& patterns);
// The GPU backend's own patterns, registered FIRST into the GPU list: a backend whose runtime needs
// a different lowering of some op registers a pattern for it here, and it takes precedence over the
// generic GPU pattern for that op. Defined by a plugged-in GPU backend (one of its
// LINGODB_GPU_BACKEND_LOWERING_SOURCES); empty for the cudaRT runtime (SubOpToControlFlow.cpp).
void populateBackendPatternsGPU(PatternRegistrar& patterns);

// Persistent GPU kernel-local state: one slot per worker in an i8* slot array.
struct KernelLocalSlot {
   mlir::Value statePtr; // i8 ref to this worker's state (slotBase + marker bytes)
   // i1, constant true: untouched slots hold the merge identity, so the merge folds every slot.
   mlir::Value markerSet;
};
// What to do to a slot when resolving it inside a kernel:
//  - None: just compute the pointer (the merge kernel).
//  - Construct: at the entry of a consuming kernel (SubOpRewriter::loadStepRequirements): record the
//    live worker count, construct the slot on first touch (gated by its marker) and rebind a
//    fragment's block-shared dedup cache. There is no separate init kernel.
enum class KLInitMode { None,
                        Construct };
// Initial capacity of a buffer whose create carries no `initial_capacity`.
static constexpr int64_t kDefaultBufferCapacity = 1024;
static constexpr int64_t kKernelLocalMarkerBytes = 8; // per-slot marker, keeps the state 8-aligned
// Per-state header at the very start of the slot array: an i64 "live worker count" the scan records
// (the number of slots it populated, a contiguous prefix) so the merge can early-exit the dead tail.
static constexpr int64_t kKernelLocalHeaderBytes = 8;
// Buffer merge reserves liveCount * this many chunk-descriptor slots in the global buffer (so the
// lock-free append never grows). Each worker's buffer holds ~1 chunk for typical inputs; this bound
// covers ~32k rows/worker, far beyond any realistic per-worker fill.
static constexpr int64_t kReserveChunksPerWorker = 16;
// Slots past the maximum worker count at the end of the slot array. The merge kernel folds slots
// in chunks of up to one maximum block, and the last chunk may run past the live slots; the
// padding keeps it in bounds and holds the merge identity (zeroed).
static constexpr int64_t kKernelLocalPadSlots = kGpuMaxBlockSize;
KernelLocalSlot resolveKernelLocalSlot(SubOpRewriter& rewriter, mlir::Value arrayI8Ref, subop::KernelLocalType klType, const KernelLocalLoweringInfo& info, mlir::TypeConverter* tc, mlir::Location loc, KLInitMode mode, mlir::Value explicitWorkerId = {}); // Patterns/KernelLocal.cpp

void implementBufferIteration(bool parallel, mlir::Value bufferIterator, mlir::Type entryType, mlir::Location loc, SubOpRewriter& rewriter, mlir::TypeConverter& typeConverter, mlir::Operation* op, std::function<void(SubOpRewriter& rewriter, mlir::Value)> fn); // Patterns/Buffer.cpp
void implementAtomicReduce(subop::ReduceOp reduceOp, SubOpRewriter& rewriter, mlir::Value valueRef, ColumnMapping& mapping); // Patterns/Reduce.cpp
mlir::func::FuncOp buildHeapCompareDeviceFn(int64_t topkId, SubOpRewriter& rewriter, mlir::TypeConverter* typeConverter, mlir::Location loc); // Patterns/Heap.cpp
// The view struct of an OA multimap (a join's hash table) as generated code reads it, by tuple
// index: {ht, htMask, maxWalk, htSize, bytes, bloom, bloomMask}. Patterns/OAMultiMap.cpp
namespace OAMultiMapView {
constexpr unsigned ht = 0, htMask = 1, maxWalk = 2, bloom = 5, bloomMask = 6;
}
mlir::Value castToOAMultiMapView(SubOpRewriter& rewriter, mlir::Location loc, mlir::Value state);
// The map's bloom prefilter: i1, false if no key hashing to `hashIdx` (index) can be in the map, so
// the probe can skip the bucket walk. Always true when the build left the filter off.
mlir::Value buildOABloomTest(SubOpRewriter& rewriter, mlir::Location loc, mlir::Value view, mlir::Value hashIdx);

// Whether a state created on the host is moved to the device (a subop.state_context_switch uses
// it): its create then builds the device runtime's struct instead of the host runtime's.
inline bool isMovedToDevice(mlir::Operation* createOp) {
   for (mlir::OpResult result : createOp->getResults()) {
      for (mlir::OpOperand& use : result.getUses()) {
         if (mlir::isa<subop::StateContextSwitchOp>(use.getOwner())) return true;
      }
   }
   return false;
}

inline std::pair<mlir::Value, mlir::Value> getGPUScanStartStep(SubOpRewriter& rewriter, mlir::Location loc, bool batchToGPU = false) {
   mlir::Value blockDimX = rewriter.create<mlir::gpu::BlockDimOp>(loc, mlir::gpu::Dimension::x);
   mlir::Value threadIdxX = rewriter.create<mlir::gpu::ThreadIdOp>(loc, mlir::gpu::Dimension::x);
   blockDimX = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), blockDimX);
   threadIdxX = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), threadIdxX);

   mlir::Value start, step;
   if (batchToGPU) { // one batch maps to the entire "GPU": start=globalTID, step=numThreads
      mlir::Value blockIdxX = rewriter.create<mlir::gpu::BlockIdOp>(loc, mlir::gpu::Dimension::x);
      blockIdxX = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), blockIdxX);
      mlir::Value gridDimX = rewriter.create<mlir::gpu::GridDimOp>(loc, mlir::gpu::Dimension::x);
      gridDimX = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), gridDimX);
      start = rewriter.create<mlir::arith::MulIOp>(loc, blockIdxX, blockDimX);
      start = rewriter.create<mlir::arith::AddIOp>(loc, start, threadIdxX);
      step = rewriter.create<mlir::arith::MulIOp>(loc, gridDimX, blockDimX);
   } else { // one batch per thread block (i.e., SM)
      start = threadIdxX;
      step = blockDimX;
   }
   return {start, step};
}

// Start and stride, as index, with which the threads of the whole grid share one range of rows:
// thread t of block b takes the rows b*blockDim + t, + gridDim*blockDim, ... (getGPUScanStartStep
// with batchToGPU gives the same as i32).
inline std::pair<mlir::Value, mlir::Value> getGPUGridStride(SubOpRewriter& rewriter, mlir::Location loc) {
   mlir::Value threadIdX = rewriter.create<mlir::gpu::ThreadIdOp>(loc, mlir::gpu::Dimension::x);
   mlir::Value blockIdX = rewriter.create<mlir::gpu::BlockIdOp>(loc, mlir::gpu::Dimension::x);
   mlir::Value blockDimX = rewriter.create<mlir::gpu::BlockDimOp>(loc, mlir::gpu::Dimension::x);
   mlir::Value gridDimX = rewriter.create<mlir::gpu::GridDimOp>(loc, mlir::gpu::Dimension::x);
   mlir::Value start = rewriter.create<mlir::arith::AddIOp>(loc, rewriter.create<mlir::arith::MulIOp>(loc, blockIdX, blockDimX), threadIdX);
   mlir::Value stride = rewriter.create<mlir::arith::MulIOp>(loc, gridDimX, blockDimX);
   return {start, stride};
}

// Fills the (still empty) body of a row comparator `fn`: (i8* left, i8* right) -> i1. It loads the
// `sortBy` members of both rows and inlines `compare`, the region of a sort or heap op that takes
// the left and then the right sort-by values and returns whether left orders before right.
inline void buildRowCompareBody(SubOpRewriter& rewriter, mlir::Location loc, mlir::func::FuncOp fn, EntryStorageHelper& storageHelper, mlir::ArrayAttr sortBy, mlir::Block* compare) {
   auto* body = new mlir::Block;
   mlir::Value left = body->addArgument(rewriter.getI8PtrType(), loc);
   mlir::Value right = body->addArgument(rewriter.getI8PtrType(), loc);
   fn.getBody().push_back(body);
   rewriter.atStartOf(body, [&](SubOpRewriter& rewriter) {
      auto leftVals = storageHelper.getValueMap(left, rewriter, loc, sortBy);
      auto rightVals = storageHelper.getValueMap(right, rewriter, loc, sortBy);
      llvm::SmallVector<mlir::Value> args;
      args.insert(args.end(), leftVals.begin(), leftVals.end());
      args.insert(args.end(), rightVals.begin(), rightVals.end());
      rewriter.inlineBlock<tuples::ReturnOpAdaptor>(compare, args, [&](tuples::ReturnOpAdaptor adaptor) {
         rewriter.create<mlir::func::ReturnOp>(loc, adaptor.getResults());
      });
   });
}

} // namespace lingodb::compiler::subop_to_cf
