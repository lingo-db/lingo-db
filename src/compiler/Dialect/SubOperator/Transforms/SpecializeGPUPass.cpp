#include "llvm/ADT/TypeSwitch.h"

#include "lingodb/compiler/Dialect/DB/IR/DBDialect.h"
#include "lingodb/compiler/Dialect/DB/IR/DBOps.h"
#include "lingodb/compiler/Dialect/SubOperator/SubOperatorDialect.h"
#include "lingodb/compiler/Dialect/SubOperator/SubOperatorOps.h"
#include "lingodb/compiler/Dialect/SubOperator/Transforms/ColumnUsageAnalysis.h"
#include "lingodb/compiler/Dialect/SubOperator/Transforms/Passes.h"
#include "lingodb/compiler/Dialect/SubOperator/Transforms/StateUsageTransformer.h"
#include "lingodb/compiler/Dialect/TupleStream/TupleStreamOps.h"
#include "lingodb/compiler/Dialect/util/UtilDialect.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
namespace {
using namespace lingodb::compiler::dialect;

/*
   GPU specialization of HashMap aggregation states, adapted to the persistent
   kernel-local shape produced by ParallelizeGPUPass:

      %g    = step { create hashmap; state_context_switch toDevice }      // global
      %k    = step { create_kernel_local<hashmap> thread_block initial {create hashmap} }
      ...   = step %scanInputs, %k [.. , true] { lookup_or_insert/reduce } // local writes
      %m    = step %g, %k [false,false] { merge_kernel_local_into %k into %g combine eq } -> hashmap
      ...   = step %m, ...                                                  // scans merged result

   This pattern turns the hashmap into the two-phase optimistic hashtable:
      - the kernel-local and the merged global become PreAggrHtFragment, so the
        merge step reduces fragment slots into one global fragment on device, and
      - a new step runs merge_one_to_one(fragment) -> PreAggrHt to build the final
        partitioned open-addressing table, which downstream consumers then scan.
*/
class IntroducePreAggrHt : public mlir::RewritePattern {
   const subop::ColumnUsageAnalysis& analysis;

   public:
   IntroducePreAggrHt(mlir::MLIRContext* context, subop::ColumnUsageAnalysis& analysis)
      : RewritePattern(subop::CreateKernelLocalOp::getOperationName(), 1, context), analysis(analysis) {}
   mlir::LogicalResult matchAndRewrite(mlir::Operation* op, mlir::PatternRewriter& rewriter) const override {
      auto klOp = mlir::cast<subop::CreateKernelLocalOp>(op);
      auto klType = mlir::cast<subop::KernelLocalType>(klOp.getRes().getType());
      auto mapType = mlir::dyn_cast_or_null<subop::HashMapType>(klType.getWrapped());
      if (!mapType) {
         return mlir::failure();
      }
      auto kStep = klOp->getParentOfType<subop::ExecutionStepOp>();
      if (!kStep || kStep.getNumResults() != 1) {
         return mlir::failure();
      }
      mlir::Value kHandle = kStep.getResult(0); // kernel_local<hashmap>

      // Locate the separate merge step (the consumer whose region arg feeds a MergeIntoOp)
      // and the scan consumer steps (which write the kernel-local).
      subop::MergeIntoOp mergeIntoOp;
      subop::ExecutionStepOp mergeStep;
      unsigned mergeKArgNum = 0;
      std::vector<subop::ExecutionStepOp> scanConsumers;
      for (auto& use : kHandle.getUses()) {
         auto step = mlir::dyn_cast_or_null<subop::ExecutionStepOp>(use.getOwner());
         if (!step) return mlir::failure();
         auto regionArg = step.getSubOps().getArgument(use.getOperandNumber());
         bool isMerge = false;
         for (auto& u2 : regionArg.getUses()) {
            if (auto mio = mlir::dyn_cast<subop::MergeIntoOp>(u2.getOwner())) {
               mergeIntoOp = mio;
               mergeStep = step;
               mergeKArgNum = use.getOperandNumber();
               isMerge = true;
            }
         }
         if (!isMerge) scanConsumers.push_back(step);
      }
      if (!mergeIntoOp || !mergeStep) {
         return mlir::failure();
      }

      // The global state that the kernel-local is merged into.
      mlir::Value gArg = mergeIntoOp.getGlobalState();
      unsigned gArgNum = mlir::cast<mlir::BlockArgument>(gArg).getArgNumber();
      mlir::Value globalState = mergeStep.getInputs()[gArgNum];
      auto producingStep = mlir::dyn_cast_or_null<subop::ExecutionStepOp>(globalState.getDefiningOp());
      if (!producingStep) return mlir::failure();

      // Preserve withLock: a lockable HashMap (GroupJoin probe target, set by ParallelizeGPUPass)
      // must carry its per-entry lock field into both the per-block fragment and the final ht so the
      // probe's subop.lock can find it (and the build's entry-lock init has a field to zero).
      auto fragmentType = subop::PreAggrHtFragmentType::get(getContext(), mapType.getKeyMembers(), mapType.getValueMembers(), mapType.getWithLock());
      auto htType = subop::PreAggrHtType::get(getContext(), mapType.getKeyMembers(), mapType.getValueMembers(), mapType.getWithLock());
      auto kernelLocalFragType = subop::KernelLocalType::get(getContext(), fragmentType, klType.getLocality());

      mlir::TypeConverter fragmentTypeConverter;
      fragmentTypeConverter.addConversion([&](subop::LookupEntryRefType lookupRefType) {
         return subop::LookupEntryRefType::get(lookupRefType.getContext(), mlir::cast<subop::LookupAbleState>(fragmentTypeConverter.convertType(lookupRefType.getState())));
      });
      fragmentTypeConverter.addConversion([&](subop::HashMapType mapType) {
         return fragmentType;
      });
      mlir::TypeConverter htTypeConverter;
      htTypeConverter.addConversion([&](subop::HashMapType mapType) {
         return htType;
      });
      htTypeConverter.addConversion([&](subop::HashMapEntryRefType refType) {
         return subop::PreAggrHTEntryRefType::get(refType.getContext(), htType);
      });
      htTypeConverter.addConversion([&](subop::LookupEntryRefType lookupRefType) {
         return subop::LookupEntryRefType::get(lookupRefType.getContext(), mlir::cast<subop::LookupAbleState>(htTypeConverter.convertType(lookupRefType.getState())));
      });
      htTypeConverter.addConversion([&](subop::ListType listType) {
         return subop::ListType::get(listType.getContext(), mlir::cast<subop::StateEntryReference>(htTypeConverter.convertType(listType.getT())));
      });
      htTypeConverter.addConversion([&](subop::OptionalType optionalType) {
         return subop::OptionalType::get(optionalType.getContext(), mlir::cast<subop::StateEntryReference>(htTypeConverter.convertType(optionalType.getT())));
      });
      subop::SubOpStateUsageTransformer fragmentTransformer(analysis, getContext(), [&](mlir::Operation* op, mlir::Type type) -> mlir::Type {
         return fragmentTypeConverter.convertType(type);
      });
      subop::SubOpStateUsageTransformer htTransformer(analysis, getContext(), [&](mlir::Operation* op, mlir::Type type) -> mlir::Type {
         return htTypeConverter.convertType(type);
      });

      auto loc = klOp->getLoc();

      // 1) Retype the per-slot recipe + kernel-local handle (hashmap -> fragment).
      {
         auto returnOp = mlir::cast<tuples::ReturnOp>(klOp.getInitFn().front().getTerminator());
         if (auto recipeCreate = mlir::dyn_cast_or_null<subop::GenericCreateOp>(returnOp.getResults()[0].getDefiningOp())) {
            recipeCreate.getRes().setType(fragmentType);
         }
         klOp.getRes().setType(kernelLocalFragType);
         kStep.getResult(0).setType(kernelLocalFragType);
      }
      // Scan consumers: kernel-local operand is flagged local, so the body sees the unwrapped fragment.
      for (auto step : scanConsumers) {
         step.updateStateType(fragmentTransformer, kHandle, kernelLocalFragType);
      }
      // Merge step: retype its block args directly. updateStateType cannot be used here because the
      // global block arg is also returned by execution_step_return (not a StateUsingSubOperator).
      mergeStep.getSubOps().getArgument(mergeKArgNum).setType(kernelLocalFragType); // kernel-local stays wrapped

      // 2) Retype the global state (hashmap -> fragment): create + context switch + producing step result.
      {
         auto term = mlir::cast<subop::ExecutionStepReturnOp>(producingStep.getSubOps().front().getTerminator());
         unsigned resultIdx = 0;
         for (auto res : producingStep.getResults()) {
            if (res == globalState) break;
            resultIdx++;
         }
         if (auto ctxSwitch = mlir::dyn_cast_or_null<subop::StateContextSwitchOp>(term.getInputs()[resultIdx].getDefiningOp())) {
            if (auto createOp = mlir::dyn_cast_or_null<subop::GenericCreateOp>(ctxSwitch.getInput().getDefiningOp())) {
               createOp.getRes().setType(fragmentType);
            }
            ctxSwitch.getInput().setType(fragmentType);
            ctxSwitch.getOutput().setType(fragmentType);
         }
         producingStep.getResult(resultIdx).setType(fragmentType);
      }
      // Retype the merge step's global block arg + MergeIntoOp result type directly (see note above).
      gArg.setType(fragmentType);
      mergeStep.getResult(0).setType(fragmentType);

      // 3) Build a step that turns the block-local fragments DIRECTLY into the final PreAggrHt,
      //    reading the kernel-local fragment array (A2: no separate append/merge step). The handle
      //    is passed as a plain (non-thread-local) input, so the merge kernel receives the array
      //    base + the liveCount header and folds all block-local fragments into the HT. The append
      //    (mergeStep) is then dead and erased, so no append kernel is generated.
      mlir::Value mergedFragment = mergeStep.getResult(0);
      std::vector<mlir::Operation*> downstream;
      for (auto& use : mergedFragment.getUses()) {
         downstream.push_back(use.getOwner());
      }

      subop::ExecutionStepOp buildHtStep;
      {
         mlir::OpBuilder::InsertionGuard guard(rewriter);
         rewriter.setInsertionPointAfter(mergeStep);
         buildHtStep = rewriter.create<subop::ExecutionStepOp>(loc, mlir::TypeRange{htType}, mlir::ValueRange{kHandle}, rewriter.getBoolArrayAttr({false}), subop::DeviceType::GPU);
         auto* block = new mlir::Block;
         buildHtStep.getSubOps().push_back(block);
         mlir::Value kArg = block->addArgument(kernelLocalFragType, loc);
         rewriter.setInsertionPointToStart(block);
         auto mergeOneToOne = rewriter.create<subop::MergeOneToOneOp>(loc, htType, kArg);
         if (!mergeIntoOp.getCombineFn().empty()) {
            mlir::IRMapping mapping;
            mergeIntoOp.getCombineFn().cloneInto(&mergeOneToOne.getCombineFn(), mapping);
         }
         if (!mergeIntoOp.getEqFn().empty()) {
            mlir::IRMapping mapping;
            mergeIntoOp.getEqFn().cloneInto(&mergeOneToOne.getEqFn(), mapping);
         }
         rewriter.create<subop::ExecutionStepReturnOp>(loc, mlir::ValueRange{mergeOneToOne.getDestinationState()});
      }
      for (auto* user : downstream) {
         if (user == buildHtStep) continue;
         if (auto step = mlir::dyn_cast_or_null<subop::ExecutionStepOp>(user)) {
            step.updateStateType(htTransformer, mergedFragment, htType);
         }
      }
      mergedFragment.replaceUsesWithIf(buildHtStep.getResult(0), [&](mlir::OpOperand& opnd) {
         return std::find(downstream.begin(), downstream.end(), opnd.getOwner()) != downstream.end();
      });
      // The append (merge_kernel_local_into) is now dead: its result is no longer read. Erase it so
      // no append kernel is emitted; the block-local fragments flow straight into the merge kernel.
      rewriter.eraseOp(mergeStep);

      return mlir::success();
   }
};
class SpecializeGPUPassSubOpPass : public mlir::PassWrapper<SpecializeGPUPassSubOpPass, mlir::OperationPass<mlir::ModuleOp>> {
   public:
   MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SpecializeGPUPassSubOpPass)
   virtual llvm::StringRef getArgument() const override { return "subop-specialize-gpu"; }

   SpecializeGPUPassSubOpPass() {}
   void getDependentDialects(mlir::DialectRegistry& registry) const override {
      registry.insert<util::UtilDialect, db::DBDialect>();
   }
   void runOnOperation() override {
      //transform "standalone" aggregation functions
      auto columnUsageAnalysis = getAnalysis<subop::ColumnUsageAnalysis>();

      mlir::RewritePatternSet patterns(&getContext());
      patterns.insert<IntroducePreAggrHt>(&getContext(), columnUsageAnalysis);
      if (mlir::applyPatternsGreedily(getOperation().getRegion(), std::move(patterns)).failed()) {
         assert(false && "should not happen");
      }
   }
};
} // end anonymous namespace

std::unique_ptr<mlir::Pass>
subop::createSpecializeGPUPass() { return std::make_unique<SpecializeGPUPassSubOpPass>(); }
