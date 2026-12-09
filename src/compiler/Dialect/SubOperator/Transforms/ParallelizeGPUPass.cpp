

#include "lingodb/compiler/Dialect/SubOperator/SubOperatorInterfaces.h"
#include "lingodb/compiler/Dialect/SubOperator/SubOperatorOps.h"
#include "lingodb/compiler/Dialect/SubOperator/Transforms/ColumnCreationAnalysis.h"
#include "lingodb/compiler/Dialect/SubOperator/Transforms/ColumnUsageAnalysis.h"
#include "lingodb/compiler/Dialect/SubOperator/Transforms/Passes.h"
#include "lingodb/compiler/Dialect/SubOperator/Transforms/StateUsageTransformer.h"
#include "lingodb/compiler/Dialect/TupleStream/Column.h"
#include "lingodb/compiler/Dialect/TupleStream/ColumnManager.h"
#include "lingodb/compiler/Dialect/TupleStream/TupleStreamDialect.h"
#include "lingodb/compiler/Dialect/TupleStream/TupleStreamOps.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/IR/Use.h"
#include "llvm/Support/Debug.h"
namespace {
using namespace lingodb::compiler::dialect;
struct ProblematicOp {
   subop::SubOperator op;
   subop::SubOperator stateAccessing; // transitive dependency (e.g., creates a col from external state that op uses)
};

struct CollisionGroup {
   std::vector<ProblematicOp> ops;
};
struct ExecutionStepAnalyzed {
   subop::SubOperator pipelineStart;
   std::vector<CollisionGroup> collisionGroups; // many problematicOps can take part in each collision
   bool notParallel = false;
};

ExecutionStepAnalyzed analyze(subop::ExecutionStepOp executionStepOp, subop::ColumnCreationAnalysis& columnCreationAnalysis) {
   ExecutionStepAnalyzed result;
   llvm::EquivalenceClasses<mlir::Operation*> equivalenceClasses;
   std::vector<ProblematicOp> problematicOps;
   llvm::DenseMap<mlir::Operation*, size_t> opToProblematicOpsIndex; // ProblematicOp is too big to be the value for an efficient llvm::DenseMap

   std::function<void(subop::SubOperator subop, const std::unordered_set<mlir::Operation*>& collisions, subop::SubOperator stateAccessing)> addProblematicOp = [&](subop::SubOperator subop, const std::unordered_set<mlir::Operation*>& collisions, subop::SubOperator stateAccessing) {
      // Aggregate ops into an equivalence class that denotes a set of subops that have RW conflicts on a member of a step-external state.
      // Example of adding a new conflict:
      //  We have recorded three lookups on some member A, then comes scatter that writes to A ->
      //   scatter is inserted and unionized with lookups (that are implicitly inserted).
      //   Then comes another lookup, for which the scatter is reported as a collision ->
      //    the new lookup is inserted and unionized through scatter with the previous three lookups -> an equivalence class now has 5 operations.
      mlir::Operation* subopAsOpPtr = subop.getOperation();
      problematicOps.push_back({subop, stateAccessing});
      opToProblematicOpsIndex[subopAsOpPtr] = problematicOps.size() - 1;
      equivalenceClasses.insert(subopAsOpPtr);
      for (auto* c : collisions) {
         equivalenceClasses.unionSets(subopAsOpPtr, c);
      }
      if (stateAccessing) {
         equivalenceClasses.unionSets(subopAsOpPtr, stateAccessing.getOperation());
      }
   };
   // Stage 1: Gather step inputs and, if an input is a state, its members as well.
   std::unordered_set<subop::Member> stepExternalStateMembers;
   llvm::DenseMap<mlir::Value, mlir::Value> stepSubopRegionArgsToStepInputs;
   for (auto [i, a] : llvm::zip(executionStepOp.getInputs(), executionStepOp.getSubOps().getArguments())) {
      auto argType = a.getType();
      stepSubopRegionArgsToStepInputs.insert({a, i});
      if (auto stateType = mlir::dyn_cast_or_null<subop::State>(argType)) {
         for (auto m : stateType.getMembers().getMembers()) {
            stepExternalStateMembers.insert(m);
         }
      }
   }
   // Stage 2: Gather all suboperators of a step region, excluding nested steps and the first suboperator.
   auto* firstOp = &*executionStepOp.getOps().begin();
   result.pipelineStart = mlir::cast<subop::SubOperator>(firstOp);
   std::vector<subop::SubOperator> pipelineOps;
   executionStepOp.getSubOps().walk([&](subop::SubOperator subOp) {
      if (firstOp != subOp.getOperation() && !mlir::isa<subop::ExecutionStepOp>(subOp.getOperation())) {
         pipelineOps.push_back(subOp);
      }
   });

   // Stage 3: Walk over suboperators from Stage 2 and, for those known to cause conflicts,
   //  analyze if a subop has RW conflict on any member of a step input state.
   std::unordered_map<subop::Member, std::vector<mlir::Operation*>> externalStateMembersReadBySubopsSoFar;
   std::unordered_map<subop::Member, std::vector<mlir::Operation*>> externalStateMembersWrittenBySubopsSoFar;
   auto getExternalStateMemberReadWriteCollisionOps = [&](subop::SubOperator subOp) {
      std::unordered_set<mlir::Operation*> collisions;
      auto currentReadMembers = subOp.getReadMembers();
      auto currentWrittenMembers = subOp.getWrittenMembers();
      for (auto r : currentReadMembers) {
         if (externalStateMembersWrittenBySubopsSoFar.contains(r)) { // potential READ AFTER WRITE
            collisions.insert(externalStateMembersWrittenBySubopsSoFar[r].begin(), externalStateMembersWrittenBySubopsSoFar[r].end());
         }
      }
      for (auto w : currentWrittenMembers) {
         if (externalStateMembersReadBySubopsSoFar.contains(w)) { // potential WRITE AFTER READ
            collisions.insert(externalStateMembersReadBySubopsSoFar[w].begin(), externalStateMembersReadBySubopsSoFar[w].end());
         }
      }
      for (auto r : currentReadMembers) {
         if (stepExternalStateMembers.contains(r)) {
            externalStateMembersReadBySubopsSoFar[r].push_back(subOp);
         }
      }
      for (auto r : currentWrittenMembers) {
         if (stepExternalStateMembers.contains(r)) {
            externalStateMembersWrittenBySubopsSoFar[r].push_back(subOp);
         }
      }
      return collisions;
   };

   // Nested states (not part of step inputs) cannot cause RW conflicts, as they are not shared among step executors.
   auto isNested = [&](mlir::Value v) { return !stepSubopRegionArgsToStepInputs.contains(v); };

   for (auto subOp : pipelineOps) {
      auto* pipelineOp = subOp.getOperation();
      auto handleColCreators = [&](subop::SubOperator subOp, subop::SubOperator colCreationSubOp) {
         auto accessesOnlyNestedState = llvm::all_of(colCreationSubOp->getOperands(), [&](mlir::Value v) { return mlir::isa<subop::State>(v.getType()) ? isNested(v) : true; });
         if (!accessesOnlyNestedState) { // if a column is created using states that are not step-local
            addProblematicOp(subOp, getExternalStateMemberReadWriteCollisionOps(subOp), colCreationSubOp); // keep track of the column creating op and column consumer op -> transitive dependency
         }
      };

      // A subop can only be problematic if it uses some state.
      if (mlir::isa<subop::StateUsingSubOperator>(pipelineOp)) {
         // Check a set of suboperators that are known to cause RW conflicts.
         if (mlir::isa<subop::ScanListOp, subop::NestedMapOp>(pipelineOp)) {
            // ignore
         } else if (auto materializeOp = mlir::dyn_cast_or_null<subop::MaterializeOp>(pipelineOp)) {
            if (!isNested(materializeOp.getState())) {
               addProblematicOp(materializeOp, getExternalStateMemberReadWriteCollisionOps(subOp), {});
            }
         } else if (auto lookupOp = mlir::dyn_cast_or_null<subop::LookupOp>(pipelineOp)) {
            // Example: we want to lookup step's input state, but some subop in this step before us writes to it -> read after write conflict
            if (!isNested(lookupOp.getState())) { // lookup external is ok, unless someone in a step writes to members we lookup.
               auto collisions = getExternalStateMemberReadWriteCollisionOps(subOp); // only aggregates members accessed by pipelineOps visited so far
               if (!collisions.empty()) {
                  addProblematicOp(lookupOp, collisions, {});
               }
            }
         } else if (auto lookupOrInsertOp = mlir::dyn_cast_or_null<subop::LookupOrInsertOp>(pipelineOp)) {
            if (!isNested(lookupOrInsertOp.getState())) {
               addProblematicOp(lookupOrInsertOp, getExternalStateMemberReadWriteCollisionOps(subOp), {});
            }
         } else if (auto reduceOp = mlir::dyn_cast_or_null<subop::ReduceOp>(pipelineOp)) { // if subops write to a column that was created using external state
            auto creationOp = mlir::cast<subop::SubOperator>(columnCreationAnalysis.getColumnCreator(&reduceOp.getRef().getColumn()));
            handleColCreators(reduceOp, creationOp);
         } else if (auto scatterOp = mlir::dyn_cast_or_null<subop::ScatterOp>(pipelineOp)) {
            auto creationOp = mlir::cast<subop::SubOperator>(columnCreationAnalysis.getColumnCreator(&scatterOp.getRef().getColumn()));
            handleColCreators(scatterOp, creationOp);
         } else if (auto gatherOp = mlir::dyn_cast_or_null<subop::GatherOp>(pipelineOp)) {
            auto creationOp = mlir::cast<subop::SubOperator>(columnCreationAnalysis.getColumnCreator(&gatherOp.getRef().getColumn()));
            handleColCreators(gatherOp, creationOp);
         } else {
            //problem: don't know how to handle
            result.notParallel = true;
         }
      } else {
         //every other operation is not really important
      }
   }

   // Stage 4: Materialize problematic operations that collide on the same member.
   for (auto it = equivalenceClasses.begin(), itEnd = equivalenceClasses.end(); it != itEnd; ++it) {
      if (it->isLeader()) {
         CollisionGroup collisionGroup;

         for (auto member = equivalenceClasses.member_begin(it); member != equivalenceClasses.member_end(); ++member) {
            auto* memberOp = *member;
            if (opToProblematicOpsIndex.contains(memberOp))
               collisionGroup.ops.push_back(problematicOps[opToProblematicOpsIndex[memberOp]]);
         }
         result.collisionGroups.push_back(collisionGroup);
      }
   }
   return result; // Per each member that causes a collision, get a set of colliding ops.
}

/*
   ------------------ CPU ------------------
   In CPU parallelization, for each scanref of a step of a group:
      1. We detect states that have any RW conflicts.
      2. We create their thread local versions and replace the orginial state usages with thread local.
      3. Thread local handling is the task of the subsequent SubopToControlFlow.

   ------------------ GPU (persistent kernel-local, CPU-like) ------------------
   Mirrors the CPU ParallelizePass rewrite: a conflicting state is turned into ONE persistent
   kernel-local handle (an array of per-worker slots, sized to device-fixed caps) that is created
   once, written by potentially several GPU steps WITHOUT merging between them, and merged into a
   single global state only by a dedicated, lazily-placed merge step before the first non-local
   consumer.

   For each conflicting (step-external) state outerState produced by some step:
      1. Create a dedicated CPU step Kstep that yields K = create_kernel_local<locality> whose initFn
         clones the per-slot creation recipe (the GenericCreateOp feeding outerState's context switch).
      2. Every GPU step that conflicts on outerState consumes K instead of outerState, with its operand flagged
         is_thread_local (reused as the generic "localize per worker" marker). The step body keeps
         seeing the unwrapped state type; the per-worker slot is resolved inside the kernel.
      3. A single merge step (inputs outerState and K) runs merge_kernel_local_into(outerState, K) and yields the
         merged global outerState', inserted before the first non-local consumer. Non-local users of outerState are
         redirected to outerState'.

   Unlike the old GPU path, the slots persist across kernels (so multiple steps can write the same
   state) and the merge is a separate kernel launch instead of an end-of-scan-kernel reduction.
*/

class ParallelizeGPUPass : public mlir::PassWrapper<ParallelizeGPUPass, mlir::OperationPass<>> {
   public:
   MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ParallelizeGPUPass)
   virtual llvm::StringRef getArgument() const override { return "subop-parallelize-gpu"; }

   struct ToLocalInfo {
      mlir::Region* combineRegion = nullptr;
      mlir::Region* compareRegion = nullptr;
      bool requiresCombine = false;
      int64_t topkId = -1; // heap (TopK) comparator id, propagated to the merge step
   };

   struct AggregatedLocalStateInfo {
      mlir::Region* combineRegion{nullptr};
      mlir::Region* compareRegion{nullptr};
      subop::ExecutionStepOp firstUse{nullptr};
      llvm::DenseSet<subop::ExecutionStepOp> laterUses;
      bool requiresCombine{false};
      int64_t topkId{-1};
      subop::KernelLocalityLvl locality{subop::KernelLocalityLvl::thread_block};
      // (step, operand index) of every GPU step that consumes G locally.
      std::vector<std::pair<subop::ExecutionStepOp, unsigned>> localConsumers;
   };

   static subop::KernelLocalityLvl localityFor(mlir::Type stateType) {
      if (mlir::isa<subop::SimpleStateType>(stateType)) return subop::KernelLocalityLvl::thread;
      if (mlir::isa<subop::BufferType>(stateType)) return subop::KernelLocalityLvl::warp;
      // TopK heaps: warp-local. A thread-block-local heap puts all 256 threads of the block on ONE
      // heap lock. Even with the per-thread cached-threshold pre-filter (TopKHeap::insertCached) --
      // which does cut the steady-state lock traffic -- block-local measured ~20x SLOWER on the TopK
      // insert at SF10 (TPC-H Q10 kernel_8 ~80ms vs ~3.8ms warp-local): the heap-fill phase and the
      // per-thread cache warmup still serialize 256-wide on the single lock. Warp locality keeps it to
      // 32-way contention across ~8 small heaps per block. (HeapAppendToGlobal's leader is locality-
      // aware, so block-local is still *correct* if ever re-selected -- it is just much slower.)
      if (mlir::isa<subop::HeapType>(stateType)) return subop::KernelLocalityLvl::warp;
      // HashMap / PreAggrHtFragment and everything else: thread-block local.
      return subop::KernelLocalityLvl::thread_block;
   }

   // Returns the GenericCreateOp-like recipe that produces state result `G` of `producingStep`,
   // i.e. the op feeding the StateContextSwitchOp that the step returns. nullptr if not the
   // expected create -> context-switch -> return shape.
   static mlir::Operation* findSlotRecipe(subop::ExecutionStepOp producingStep, mlir::Value outerState) {
      unsigned resultIdx = 0;
      bool found = false;
      for (auto res : producingStep.getResults()) {
         if (res == outerState) {
            found = true;
            break;
         }
         resultIdx++;
      }
      if (!found) return nullptr;
      auto term = mlir::dyn_cast<subop::ExecutionStepReturnOp>(producingStep.getSubOps().front().getTerminator());
      if (!term || resultIdx >= term.getInputs().size()) return nullptr;
      auto* returned = term.getInputs()[resultIdx].getDefiningOp();
      auto ctxSwitch = mlir::dyn_cast_or_null<subop::StateContextSwitchOp>(returned);
      if (!ctxSwitch) return nullptr;
      return ctxSwitch.getInput().getDefiningOp();
   }

   void runOnOperation() override {
      std::vector<subop::ExecutionGroupOp> executionGroupOps;
      getOperation()->walk([&](subop::ExecutionGroupOp executionGroupOp) {
         executionGroupOps.push_back(executionGroupOp);
      });
      for (auto executionGroupOp : executionGroupOps) {
         auto columnCreationAnalysis = getAnalysis<subop::ColumnCreationAnalysis>(); // used for conflict analysis
         auto& columnUsageAnalysis = getAnalysis<subop::ColumnUsageAnalysis>(); // used for the lock type-propagation
         auto& colManager = getContext().getLoadedDialect<tuples::TupleStreamDialect>()->getColumnManager();
         // Outer (group-level) state value G -> aggregated info. MapVector keeps deterministic order.
         llvm::MapVector<mlir::Value, AggregatedLocalStateInfo> statesInfo;
         // Entry-ref column -> the (outer state G, conflicting op) that must run under a per-entry
         // subop.lock. This is the GroupJoin probe pattern: a reduce into the SHARED hashmap reached
         // via a plain subop.lookup (not lookup_or_insert, so it cannot be localized into per-block
         // fragments). Mirrors the CPU ParallelizePass toLock path.
         std::map<tuples::Column*, std::vector<std::pair<mlir::Value, mlir::Operation*>>> toLockGlobal;

         executionGroupOp->walk<mlir::WalkOrder::PreOrder>([&](subop::ExecutionStepOp executionStepOp) {
            auto scanRefsOp = mlir::dyn_cast_or_null<subop::ScanRefsOp>(*executionStepOp.getSubOps().getOps().begin());
            if (!executionStepOp.isOnGPU() || !scanRefsOp || scanRefsOp->hasAttr("sequential")) {
               return;
            }
            // step region arg -> (outer input G, operand index)
            llvm::DenseMap<mlir::Value, std::pair<mlir::Value, unsigned>> argToOuter;
            unsigned idx = 0;
            for (auto [i, a] : llvm::zip(executionStepOp.getInputs(), executionStepOp.getSubOps().getArguments())) {
               argToOuter[a] = {i, idx++};
            }

            ExecutionStepAnalyzed analyzed = analyze(executionStepOp, columnCreationAnalysis);
            bool canBeParallel = true;
            llvm::MapVector<mlir::Value, ToLocalInfo> localThisStep; // keyed by the outer state
            std::unordered_set<mlir::Operation*> markAsAtomic;
            std::map<tuples::Column*, std::vector<std::pair<mlir::Value, mlir::Operation*>>> toLock; // keyed by entry-ref column

            // Record a conflicting op that accesses the shared hashmap `state` (a block arg) via a
            // plain lookup -> it must run under a per-entry lock keyed on `refColumn`.
            auto recordLock = [&](mlir::Value blockArgState, tuples::Column* refColumn, mlir::Operation* op) {
               auto it = argToOuter.find(blockArgState);
               if (it == argToOuter.end()) {
                  canBeParallel = false;
                  return;
               }
               toLock[refColumn].push_back({it->second.first, op});
            };

            auto recordLocal = [&](mlir::Value blockArgState, mlir::Region* combine, mlir::Region* compare, bool requiresCombine, int64_t topkId = -1) {
               auto it = argToOuter.find(blockArgState);
               if (it == argToOuter.end()) {
                  canBeParallel = false;
                  return;
               }
               mlir::Value outerState = it->second.first;
               auto& info = localThisStep[outerState];
               if (combine) info.combineRegion = combine;
               if (compare) info.compareRegion = compare;
               if (requiresCombine) info.requiresCombine = true;
               if (topkId >= 0) info.topkId = topkId;
            };

            // Trace an entry-ref column back to the subop.lookup that produced it (directly or through
            // an unwrap_optional_ref) and return the SHARED state it probes -- null if the chain is not
            // a plain lookup. This is the GroupJoin probe shape: lookup -> [unwrap] -> reduce/scatter.
            // The state-access op for such a ref is the unwrap (no state operand), so analyze()'s
            // collision detection does not flag these ops; we detect them directly below.
            std::function<mlir::Value(tuples::Column*)> probedLookupState = [&](tuples::Column* refColumn) -> mlir::Value {
               auto* creator = columnCreationAnalysis.getColumnCreator(refColumn);
               if (auto lookupOp = mlir::dyn_cast_or_null<subop::LookupOp>(creator)) return lookupOp.getState();
               if (auto unwrap = mlir::dyn_cast_or_null<subop::UnwrapOptionalRefOp>(creator)) return probedLookupState(&unwrap.getOptionalRef().getColumn());
               return {};
            };

            for (auto& collisionGroup : analyzed.collisionGroups) {
               for (auto& problematicOp : collisionGroup.ops) {
                  if (auto lookupOrInsertOp = mlir::dyn_cast_or_null<subop::LookupOrInsertOp>(problematicOp.op.getOperation())) {
                     recordLocal(lookupOrInsertOp.getState(), nullptr, &lookupOrInsertOp.getEqFn(), true);
                  } else if (auto materializeOp = mlir::dyn_cast_or_null<subop::MaterializeOp>(problematicOp.op.getOperation())) {
                     if (!mlir::isa<subop::ResultTableType>(materializeOp.getState().getType())) {
                        int64_t tkId = -1;
                        if (auto a = materializeOp->getAttrOfType<mlir::IntegerAttr>("topk_id")) tkId = a.getInt();
                        recordLocal(materializeOp.getState(), nullptr, nullptr, false, tkId);
                     }
                  } else if (auto reduceOp = mlir::dyn_cast_or_null<subop::ReduceOp>(problematicOp.op.getOperation())) {
                     auto stateAccessing = problematicOp.stateAccessing;
                     if (auto lookupOp = mlir::dyn_cast_or_null<subop::LookupOp>(stateAccessing.getOperation())) {
                        auto state = lookupOp.getState();
                        if (mlir::isa<subop::SimpleStateType>(state.getType()) && mlir::dyn_cast_or_null<subop::SimpleStateType>(state.getType()).getMembers().getMembers().size() == reduceOp.getMembers().size() && !reduceOp.getCombine().empty()) {
                           recordLocal(state, &reduceOp.getCombine(), nullptr, true);
                        }
                     } else if (auto lookupOrInsertOp = mlir::dyn_cast_or_null<subop::LookupOrInsertOp>(stateAccessing.getOperation())) {
                        recordLocal(lookupOrInsertOp.getState(), &reduceOp.getCombine(), nullptr, true);
                     }
                  } else if (auto scatterOp = mlir::dyn_cast_or_null<subop::ScatterOp>(problematicOp.op.getOperation())) {
                     if (collisionGroup.ops.size() == 1) {
                        markAsAtomic.insert(scatterOp);
                     } else {
                        canBeParallel = false;
                     }
                  } else if (mlir::dyn_cast_or_null<subop::GatherOp>(problematicOp.op.getOperation())) {
                  } else {
                     canBeParallel = false;
                     llvm::dbgs() << "unknown op to handle:\n"
                                  << problematicOp.op << "\n";
                  }
               }
            }

            // GroupJoin probe detection (independent of the collision groups above, which miss it):
            // a reduce whose entry ref derives from a plain subop.lookup into a step-external HashMap
            // shares that entry with concurrent probe rows -> guard the read-modify-write with a
            // per-entry lock. (The marker scatter on the same entry stays atomic: it is an idempotent
            // constant-true write, so it needs no mutual exclusion with the reduce's distinct members.)
            executionStepOp.getSubOps().walk([&](subop::ReduceOp reduceOp) {
               auto* refCol = &reduceOp.getRef().getColumn();
               auto state = probedLookupState(refCol);
               if (!state || !mlir::isa<subop::HashMapType>(state.getType())) return;
               if (!argToOuter.count(state)) return; // only step-external (shared) state needs locking
               recordLock(state, refCol, reduceOp.getOperation());
            });

            if (!canBeParallel) {
               scanRefsOp.dump();
               return;
            }

            scanRefsOp->setAttr("parallel", mlir::UnitAttr::get(&getContext()));
            for (auto& [outerState, info] : localThisStep) {
               // Verify the producing step has the expected create -> context-switch -> return shape;
               // otherwise we cannot build a per-slot recipe, so skip localizing this state.
               auto producingStep = mlir::dyn_cast_or_null<subop::ExecutionStepOp>(outerState.getDefiningOp());
               if (!producingStep || !findSlotRecipe(producingStep, outerState)) {
                  continue;
               }
               // locate operand index of G in this step
               unsigned operandIdx = 0;
               bool foundIdx = false;
               for (auto [i, in] : llvm::enumerate(executionStepOp.getInputs())) {
                  if (in == outerState) {
                     operandIdx = i;
                     foundIdx = true;
                     break;
                  }
               }
               if (!foundIdx) continue;

               auto& agg = statesInfo[outerState];
               if (!agg.firstUse) {
                  agg.firstUse = executionStepOp;
                  agg.locality = localityFor(outerState.getType());
               } else {
                  agg.laterUses.insert(executionStepOp);
               }
               if (info.combineRegion) agg.combineRegion = info.combineRegion;
               if (info.compareRegion) agg.compareRegion = info.compareRegion;
               if (info.topkId >= 0) agg.topkId = info.topkId;
               agg.requiresCombine |= info.requiresCombine;
               agg.localConsumers.push_back({executionStepOp, operandIdx});

               // Flag the operand as localized (reuse is_thread_local as the generic per-worker marker).
               std::vector<mlir::Attribute> attrs(executionStepOp.getIsThreadLocal().begin(), executionStepOp.getIsThreadLocal().end());
               attrs[operandIdx] = mlir::BoolAttr::get(&getContext(), true);
               executionStepOp.setIsThreadLocalAttr(mlir::ArrayAttr::get(&getContext(), attrs));
            }
            for (auto* mA : markAsAtomic) {
               mA->setAttr("atomic", mlir::UnitAttr::get(&getContext()));
            }
            for (auto& [col, vec] : toLock) {
               auto& g = toLockGlobal[col];
               g.insert(g.end(), vec.begin(), vec.end());
            }
         });

         // Make every locked hashmap state lockable (withLock) and propagate the new type through its
         // uses, BEFORE the localize/merge rewrite below reads G.getType() to build the kernel-local
         // and merge steps -- so the per-block fragment and the final ht both carry the lock field.
         for (auto& toLock : toLockGlobal) {
            auto stateVal = toLock.second.front().first;
            auto hashMapType = mlir::dyn_cast<subop::HashMapType>(stateVal.getType());
            if (!hashMapType || hashMapType.getWithLock()) continue;
            auto newType = subop::HashMapType::get(&getContext(), hashMapType.getKeyMembers(), hashMapType.getValueMembers(), true);
            auto executionStep = mlir::cast<subop::ExecutionStepOp>(stateVal.getDefiningOp());
            auto returnOp = mlir::cast<subop::ExecutionStepReturnOp>(executionStep.getSubOps().front().getTerminator());
            auto createOp = mlir::cast<subop::GenericCreateOp>(returnOp.getOperand(0).getDefiningOp());
            createOp->getResult(0).setType(newType);
            executionStep->getResult(0).setType(newType);

            mlir::TypeConverter htTypeConverter;
            htTypeConverter.addConversion([&](subop::HashMapType mapType) {
               return subop::HashMapType::get(&getContext(), mapType.getKeyMembers(), mapType.getValueMembers(), true);
            });
            htTypeConverter.addConversion([&](subop::HashMapEntryRefType refType) {
               return subop::HashMapEntryRefType::get(refType.getContext(), subop::HashMapType::get(refType.getContext(), refType.getHashMap().getKeyMembers(), refType.getHashMap().getValueMembers(), true));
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
            subop::SubOpStateUsageTransformer htTransformer(columnUsageAnalysis, &getContext(), [&](mlir::Operation* op, mlir::Type type) -> mlir::Type {
               return htTypeConverter.convertType(type);
            });
            for (auto& u : stateVal.getUses()) {
               auto step = mlir::cast<subop::ExecutionStepOp>(u.getOwner());
               htTransformer.updateValue(step.getSubOps().getArgument(u.getOperandNumber()), newType);
               step.getSubOps().getArgument(u.getOperandNumber()).setType(newType);
            }
            // Wrap the conflicting ops (reduce / marker scatter) in a single per-entry subop.lock.
            mlir::OpBuilder builder(toLock.second.front().second);
            auto tupleStream = toLock.second.front().second->getOperand(0);
            auto lockOp = builder.create<subop::LockOp>(builder.getUnknownLoc(), tupleStream, colManager.createRef(htTransformer.getNewColumn(toLock.first)));
            auto* block = new mlir::Block;
            auto tupleStream2 = block->addArgument(tuples::TupleStreamType::get(&getContext()), builder.getUnknownLoc());
            for (auto [val, op] : toLock.second) {
               op->remove();
               block->push_back(op);
            }
            for (auto [val, op] : toLock.second) {
               if (op->getOperand(0) == tupleStream) {
                  op->setOperand(0, tupleStream2);
               }
            }
            auto* lastOp = toLock.second.back().second;
            builder.setInsertionPointToEnd(block);
            if (lastOp->getNumResults() > 0) {
               mlir::Value lastResult = lastOp->getResult(0);
               lastResult.replaceAllUsesWith(lockOp.getRes());
               builder.create<tuples::ReturnOp>(builder.getUnknownLoc(), lastResult);
            } else {
               builder.create<tuples::ReturnOp>(builder.getUnknownLoc());
            }
            lockOp.getNested().push_back(block);
         }

         // Rewrite each conflicting state: build the persistent kernel-local, redirect local
         // consumers to it, and insert a single separate merge step.
         for (auto& [outerState, agg] : statesInfo) {
            auto producingStep = mlir::cast<subop::ExecutionStepOp>(outerState.getDefiningOp());
            auto* recipe = findSlotRecipe(producingStep, outerState);
            assert(recipe && "producing step lost its slot recipe");
            auto stateType = mlir::cast<subop::State>(outerState.getType());
            auto kernelLocalType = subop::KernelLocalType::get(&getContext(), stateType, agg.locality);

            mlir::OpBuilder builder(&getContext());

            // 1) Dedicated CPU step that creates the persistent kernel-local handle (slot array +
            //    per-slot "initialized" markers). Slots are lazily initialized on first touch in
            //    the consuming kernel (marker-guarded, like the CPU ThreadLocal null-slot check),
            //    so no device init kernel is needed and the merge can skip untouched slots.
            builder.setInsertionPointAfter(producingStep);
            auto kStep = builder.create<subop::ExecutionStepOp>(producingStep->getLoc(), mlir::TypeRange{kernelLocalType}, mlir::ValueRange{}, builder.getBoolArrayAttr({}), subop::DeviceType::CPU);
            mlir::Value kHandle;
            {
               mlir::OpBuilder::InsertionGuard guard(builder);
               auto* block = new mlir::Block;
               kStep.getSubOps().push_back(block);
               builder.setInsertionPointToStart(block);
               auto createKernelLocal = builder.create<subop::CreateKernelLocalOp>(producingStep->getLoc(), kernelLocalType, agg.locality);
               auto* initBlock = new mlir::Block;
               createKernelLocal.getInitFn().push_back(initBlock);
               {
                  mlir::OpBuilder::InsertionGuard guard2(builder);
                  builder.setInsertionPointToStart(initBlock);
                  auto* clonedRecipe = builder.clone(*recipe);
                  builder.create<tuples::ReturnOp>(producingStep->getLoc(), clonedRecipe->getResult(0));
               }
               builder.create<subop::ExecutionStepReturnOp>(producingStep->getLoc(), mlir::ValueRange{createKernelLocal.getRes()});
               kHandle = kStep.getResult(0);
            }

            // 2) Redirect local consumers from G to the kernel-local handle (operand already flagged).
            for (auto& [step, operandIdx] : agg.localConsumers) {
               step->setOperand(operandIdx, kHandle);
            }

            // 3) Collect the remaining (non-local) users of G and insert a single merge step.
            std::vector<mlir::Operation*> mergedUsers;
            for (auto& use : outerState.getUses()) {
               mergedUsers.push_back(use.getOwner());
            }
            if (mergedUsers.empty()) {
               // Nothing reads the merged result; the local writes are unobserved. Leave as-is.
               continue;
            }
            std::sort(mergedUsers.begin(), mergedUsers.end(), [](mlir::Operation* a, mlir::Operation* b) { return a->isBeforeInBlock(b); });

            builder.setInsertionPoint(mergedUsers.front());
            auto mergeStep = builder.create<subop::ExecutionStepOp>(producingStep->getLoc(), mlir::TypeRange{stateType}, mlir::ValueRange{outerState, kHandle}, builder.getBoolArrayAttr({false, false}), subop::DeviceType::GPU);
            {
               mlir::OpBuilder::InsertionGuard guard(builder);
               auto* block = new mlir::Block;
               auto gArg = block->addArgument(stateType, producingStep->getLoc());
               auto kArg = block->addArgument(kernelLocalType, producingStep->getLoc());
               mergeStep.getSubOps().push_back(block);
               builder.setInsertionPointToStart(block);
               auto mergeInto = builder.create<subop::MergeIntoOp>(producingStep->getLoc(), gArg, kArg, agg.locality);
               if (agg.topkId >= 0) mergeInto->setAttr("topk_id", builder.getI64IntegerAttr(agg.topkId));
               if (agg.combineRegion) {
                  mlir::IRMapping mapping;
                  agg.combineRegion->cloneInto(&mergeInto.getCombineFn(), mapping);
               }
               if (agg.compareRegion) {
                  mlir::IRMapping mapping;
                  agg.compareRegion->cloneInto(&mergeInto.getEqFn(), mapping);
               }
               builder.create<subop::ExecutionStepReturnOp>(producingStep->getLoc(), mlir::ValueRange{gArg});
            }
            outerState.replaceUsesWithIf(mergeStep.getResult(0), [&](mlir::OpOperand& op) {
               return std::find(mergedUsers.begin(), mergedUsers.end(), op.getOwner()) != mergedUsers.end();
            });
         }
      }
   }
};
} // end anonymous namespace

std::unique_ptr<mlir::Pass> lingodb::compiler::dialect::subop::createParallelizeGPUPass() { return std::make_unique<ParallelizeGPUPass>(); }
