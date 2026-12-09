// Inserts subop.buffering ops (per-warp tuple buffers, see Patterns/Buffering.cpp in the
// SubOpToControlFlow lowering) behind GPU pipeline stages that leave lanes idle: single-match join
// probes, bloom-filtered growing joins, and selective filters. GPU-enabled builds only: the CPU
// lowering has no buffering op. Runs right after PullGatherUp.
#include "lingodb/compiler/Dialect/SubOperator/SubOperatorOps.h"
#include "lingodb/compiler/Dialect/SubOperator/Transforms/ColumnCreationAnalysis.h"
#include "lingodb/compiler/Dialect/SubOperator/Transforms/ColumnUsageAnalysis.h"
#include "lingodb/compiler/Dialect/SubOperator/Transforms/Passes.h"
#include "lingodb/compiler/Dialect/TupleStream/TupleStreamOps.h"

#include "mlir/IR/BuiltinOps.h"

#include <cstdlib>
#include <functional>
#include <unordered_set>

namespace {
using namespace lingodb::compiler::dialect;

class InsertGPUWarpBuffersPass : public mlir::PassWrapper<InsertGPUWarpBuffersPass, mlir::OperationPass<mlir::ModuleOp>> {
   public:
   MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InsertGPUWarpBuffersPass)
   virtual llvm::StringRef getArgument() const override { return "subop-insert-gpu-warp-buffers"; }
   void getRecursivelyUsedColumns(std::unordered_set<tuples::Column*>& usedColumns, mlir::Operation* op) {
      const auto& currentUsed = subop::ColumnUsageAnalysis::getUsedColumnsForOp(op);
      usedColumns.insert(currentUsed.begin(), currentUsed.end());
      for (auto res : op->getResults()) {
         if (mlir::isa<tuples::TupleStreamType>(res.getType())) {
            for (auto* user : res.getUsers()) {
               getRecursivelyUsedColumns(usedColumns, user);
            }
         }
      }
   }
   void getRequired(std::unordered_set<tuples::Column*>& requiredColumns, const std::unordered_set<tuples::Column*>& usedColumns, mlir::Operation* op) {
      const auto& createdCols = subop::ColumnCreationAnalysis::getCreatedColumnsForOp(op);
      for (auto* c : createdCols) {
         if (usedColumns.contains(c)) {
            requiredColumns.insert(c);
         }
      }
      for (auto operand : op->getOperands()) {
         if (mlir::isa<tuples::TupleStreamType>(operand.getType())) {
            if (auto* defOp = operand.getDefiningOp()) {
               getRequired(requiredColumns, usedColumns, defOp);
            }
         }
      }
   }
   void runOnOperation() override {
      // Inserting BufferingOps is only meaningful for the GPU backend; on the
      // CPU path the buffering op is not lowered and trips column-replacement
      // assertions (e.g. SubOpStateUsageTransformer::replaceColumn).
      int lookupCount = 0;
      // True if `scanList` is reached, within the same pipeline, *through* a
      // growing (non-single_match) join. The per-warp materialization buffer is a
      // fixed 2*warpSize slots, drained once per scan-base-block row. A single_match
      // scan_list on its own stores <=1/lane/base-row (can't overflow), but if a
      // GROWING join sits upstream, the buffered scan_list runs once per fanned-out
      // tuple -- many times per base row -- so the per-warp offset creeps past
      // 2*warpSize and clobbers the neighbouring warp's slots (TPC-H q10: nation
      // join buffered downstream of the customer<-orders growing join -> CUDA
      // "unspecified launch failure"). Walk the input-stream chain and bail if any
      // upstream op contains a non-single_match scan_list.
      auto reachedThroughGrowingJoin = [](subop::ScanListOp scanList) -> bool {
         auto nestedMap = scanList->getParentOfType<subop::NestedMapOp>();
         if (!nestedMap) return false;
         mlir::Value stream = nestedMap->getNumOperands() > 0 ? nestedMap->getOperand(0) : mlir::Value();
         llvm::SmallPtrSet<mlir::Operation*, 16> visited;
         while (stream && mlir::isa<tuples::TupleStreamType>(stream.getType())) {
            auto* def = stream.getDefiningOp();
            if (!def || !visited.insert(def).second) break;
            bool growing = false;
            def->walk([&](subop::ScanListOp other) {
               if (other != scanList && !other->hasAttr("single_match")) growing = true;
            });
            if (growing) return true;
            stream = def->getNumOperands() > 0 ? def->getOperand(0) : mlir::Value();
         }
         return false;
      };
      getOperation()->walk([&](subop::ScanListOp op) {
         // Conservative GPU buffering: only buffer scan_lists whose probe yields
         // <=1 match (stamped `single_match` in RelAlgToSubOp from build-key
         // uniqueness). The per-warp buffer is fixed-size and only stays bounded
         // for <=1 fan-out; growing joins would overrun it (cross-warp corruption,
         // e.g. q9) so they keep the inline divergent path instead.
         if (!op->hasAttr("single_match")) return;
         // Kill switch (diagnosis aid): LINGODB_JOIN_BUFFER=0 disables join-probe buffering.
         static const bool bufferJoinsEnabled = [] {
            const char* e = getenv("LINGODB_JOIN_BUFFER");
            return !(e && e[0] == '0');
         }();
         if (!bufferJoinsEnabled) return;
         // ...and only when not reached through an upstream growing join (q10).
         if (reachedThroughGrowingJoin(op)) return;
         // Skip buffering when the scan_list feeds a subop.scatter -- the semi/anti/mark-join marker
         // path: scan_list -> map -> scatter(marker), and a LATER step does scan(marker) -> filter.
         // Buffering defers its downstream to the kernel's drain point, which reorders the marker
         // WRITE (scatter) past the subsequent marker READ -> the marker reads false -> every probe
         // row is dropped (TPC-H q20; the `col IN (subquery)` semi-join generally). These scan_lists
         // are single_match (<=1 match) so buffering gives no load-balancing benefit here anyway;
         // normal joins (scan_list -> gather -> output, no scatter) keep buffering.
         {
            bool feedsScatter = false;
            std::function<void(mlir::Operation*)> findScatter = [&](mlir::Operation* o) {
               if (feedsScatter) return;
               if (mlir::isa<subop::ScatterOp>(o)) {
                  feedsScatter = true;
                  return;
               }
               for (auto res : o->getResults())
                  if (mlir::isa<tuples::TupleStreamType>(res.getType()))
                     for (auto* user : res.getUsers()) findScatter(user);
            };
            for (auto* user : op->getUsers()) findScatter(user);
            if (feedsScatter) return;
         }
         if (lookupCount < 10) {
            auto nestedMapOp = op->getParentOfType<subop::NestedMapOp>();
            std::unordered_set<tuples::Column*> usedColumns;
            std::unordered_set<tuples::Column*> requiredColumns;
            for (auto* user : op->getUsers()) {
               getRecursivelyUsedColumns(usedColumns, user);
            }
            for (auto* user : nestedMapOp->getUsers()) {
               getRecursivelyUsedColumns(usedColumns, user);
            }

            getRequired(requiredColumns, usedColumns, op);
            getRequired(requiredColumns, usedColumns, nestedMapOp);

            // Columns created DOWNSTREAM of the scan_list (by its transitive users, e.g. a map that
            // computes @marker for an EXISTS/mark-join) do not exist yet at the buffering point, so
            // they must not be buffered -- they are recomputed after the buffer is scanned. Including
            // them made a later pass try to pull e.g. @marker in as a nested_map parameter, which is
            // unresolvable ("Could not resolve column reference @marker::@marker").
            std::unordered_set<tuples::Column*> downstreamCreated;
            std::function<void(mlir::Operation*)> collectDownstream = [&](mlir::Operation* o) {
               const auto& created = subop::ColumnCreationAnalysis::getCreatedColumnsForOp(o);
               downstreamCreated.insert(created.begin(), created.end());
               for (auto res : o->getResults()) {
                  if (mlir::isa<tuples::TupleStreamType>(res.getType())) {
                     for (auto* user : res.getUsers()) collectDownstream(user);
                  }
               }
            };
            for (auto* user : op->getUsers()) collectDownstream(user);
            // Also exclude columns created downstream of the *nested_map* (not just the
            // scan_list): PullGatherUp pulls a gather past the buffer, so e.g. a join's
            // @n2::@n_name is (re)created by a gather on the nested_map's result -- it is NOT
            // available inside the nested_map at the buffering point. Buffering it there resolved
            // to a stale/wrong value (q8: n2.n_name came out as n1.n_name -> wrong mkt_share).
            // It is correctly recomputed by the pulled-up gather from the (buffered) entry ref.
            if (nestedMapOp)
               for (auto* user : nestedMapOp->getUsers()) collectDownstream(user);

            mlir::OpBuilder builder(&getContext());
            builder.setInsertionPointAfter(op);
            llvm::SmallVector<mlir::Attribute> attrs;
            auto& colManager = op.getContext()->getLoadedDialect<tuples::TupleStreamDialect>()->getColumnManager();
            bool buffersStateRef = false;
            for (auto* x : requiredColumns) {
               if (downstreamCreated.contains(x)) continue; // not available at the buffering point
               // A subop-typed column (another scan/lookup's ENTRY REF) cannot be carried
               // across the drain: a later nested_map that takes it as a parameter loses the
               // producer scoping ("Could not resolve column reference", TPC-DS q65 -- the
               // correlated store-average subquery's list ref). Keep such probes inline.
               buffersStateRef |= x->type.getDialect().getNamespace() == "subop";
               attrs.push_back(colManager.createRef(x));
            }
            if (buffersStateRef) return;
            // The buffering's `renamed` attr lists columns the buffer needs to
            // store per tuple, including ones that come from the surrounding
            // nested_map's iteration tuple (its first block argument). Those
            // columns are not on the scan_list's output stream yet, so combine
            // the parent tuple onto the stream first; then the buffering can
            // resolve every column in `renamed` from its input.
            mlir::Value bufferingInput = op.getRes();
            if (nestedMapOp && nestedMapOp.getRegion().getNumArguments() > 0) {
               auto parentTuple = nestedMapOp.getRegion().getArgument(0);
               auto combinedStream = builder.create<subop::CombineTupleOp>(op->getLoc(), op.getRes(), parentTuple);
               op.getRes().replaceAllUsesExcept(combinedStream.getResult(), combinedStream);
               bufferingInput = combinedStream.getResult();
               builder.setInsertionPointAfter(combinedStream);
            }
            auto bufferingOp = builder.create<subop::BufferingOp>(op->getLoc(), bufferingInput, builder.getArrayAttr(attrs));
            bufferingInput.replaceAllUsesExcept(bufferingOp.getResult(), bufferingOp);
            lookupCount++;
         }
      });

      // PART 3 (LINGODB_OA_FILTER_EMPTY): selective GROWING inner joins are skipped by the buffering
      // above (multi-match would overrun the fixed buffer). Instead, insert a bloom-only emptiness check
      // BEFORE the lookup (subop.filter_empty_list, drops definite-misses) + a buffering, so the lookup +
      // nested_map run over a dense, load-balanced stream. The lookup is unchanged (just consumes the
      // buffered stream) -- no second lookup. Valid only for inner-join nested_maps (default
      // omit-on-no-tuple semantic); bail on a scatter (semi/anti/mark marker path).
      // Default ON; set LINGODB_OA_FILTER_EMPTY=0 to disable (kill switch).
      if (const char* feEnv = getenv("LINGODB_OA_FILTER_EMPTY"); !(feEnv && feEnv[0] == '0')) {
         auto& colManager = getContext().getLoadedDialect<tuples::TupleStreamDialect>()->getColumnManager();
         std::vector<subop::LookupOp> lookups;
         getOperation()->walk([&](subop::LookupOp l) { lookups.push_back(l); });
         for (auto lookupOp : lookups) {
            if (!mlir::isa<subop::OAMultiMapType>(lookupOp.getState().getType())) continue;
            subop::NestedMapOp nestedMapOp;
            bool ok = true;
            for (auto* u : lookupOp.getRes().getUsers()) {
               if (auto nm = mlir::dyn_cast<subop::NestedMapOp>(u)) {
                  if (nestedMapOp) {
                     ok = false;
                     break;
                  }
                  nestedMapOp = nm;
               } else {
                  ok = false;
                  break;
               }
            }
            if (!ok || !nestedMapOp) continue;
            // (2) selectivity gate: only fire on probes RelAlgToSubOp stamped as selective (build <<
            // probe -> most probe rows miss). Non-selective joins have no misses to drop, so the bloom
            // prefilter + buffer would be pure overhead.
            if (!lookupOp->hasAttr("subop_selective_probe")) continue;
            bool growing = false, hasScatter = false;
            nestedMapOp.walk([&](subop::ScanListOp sl) { if (!sl->hasAttr("single_match")) growing = true; });
            nestedMapOp.walk([&](subop::ScatterOp) { hasScatter = true; });
            if (!growing || hasScatter) continue;
            auto inputStream = lookupOp.getStream();
            auto* inputDef = inputStream.getDefiningOp();
            if (!inputDef) continue;
            // Overflow guard (q17/q36; same hazard as the scan_list gate above): if the probe's
            // input stream is already fanned out by an upstream GROWING join, one scan-base row
            // can emit many bloom survivors -- more than the fixed 2*warpSize warp-buffer slots
            // between drains -> cross-warp corruption / trap. Keep the inline path there.
            {
               bool upstreamGrowing = false;
               mlir::Value stream = inputStream;
               llvm::SmallPtrSet<mlir::Operation*, 16> visited;
               while (stream && mlir::isa<tuples::TupleStreamType>(stream.getType())) {
                  auto* def = stream.getDefiningOp();
                  if (!def || !visited.insert(def).second) break;
                  def->walk([&](subop::ScanListOp other) {
                     if (!other->hasAttr("single_match")) upstreamGrowing = true;
                  });
                  if (upstreamGrowing) break;
                  stream = def->getNumOperands() > 0 ? def->getOperand(0) : mlir::Value();
               }
               if (upstreamGrowing) continue;
            }
            // columns available on the lookup's INPUT stream that the lookup + downstream use
            std::unordered_set<tuples::Column*> usedColumns, requiredColumns;
            getRecursivelyUsedColumns(usedColumns, lookupOp);
            getRequired(requiredColumns, usedColumns, inputDef);
            for (auto k : lookupOp.getKeys())
               requiredColumns.insert(&mlir::cast<tuples::ColumnRefAttr>(k).getColumn());
            if (requiredColumns.empty()) continue;
            mlir::OpBuilder builder(lookupOp);
            // 1) bloom-only emptiness check before the lookup (uses the lookup's state + keys)
            auto femp = builder.create<subop::FilterEmptyListOp>(lookupOp.getLoc(), inputStream, lookupOp.getState(), lookupOp.getKeys());
            // 2) buffer the dense survivors
            llvm::SmallVector<mlir::Attribute> attrs;
            for (auto* x : requiredColumns) attrs.push_back(colManager.createRef(x));
            auto bufferingOp = builder.create<subop::BufferingOp>(lookupOp.getLoc(), femp.getResult(), builder.getArrayAttr(attrs));
            // Top-level sink (the filter_empty probe runs on the lookup's input stream, a single
            // convergent lane-wave) -> the warp-buffer offset can stay in registers (advanced by a
            // ballot at the drain point) instead of a shared-memory counter. See BufferingLowering.
            bufferingOp->setAttr("subop_warp_uniform_fill", builder.getUnitAttr());
            // 3) the (unchanged) lookup now consumes the buffered stream
            lookupOp->setOperand(0, bufferingOp.getResult());
         }
      }

      // --- Buffer LOW-SELECTIVITY filters (on by default) ----------------------
      // A selective scf.if(pred) leaves the failing lanes idle through the whole
      // downstream pipeline. The same warp-buffer machinery used for join probes
      // recovers that: write surviving tuples into the per-warp buffer and drain a
      // compacted full warp once >=32 accumulate. A filter has fan-out <=1 (it only
      // drops tuples), so unlike a join it can NEVER overflow the 2*warpSize buffer
      // -- no `single_match` stamp needed. Tuning knobs:
      //   LINGODB_FILTER_BUFFER=0     -- disable (kill switch; on otherwise)
      //   LINGODB_FILTER_BUFFER_SEL=f -- only buffer filters with estimated
      //                                  selectivity <= f (default 0.5, the top of
      //                                  the measured TPC-H SF10 plateau; a near
      //                                  pass-through filter has no divergence to
      //                                  recover and buffering would be pure overhead).
      static const bool bufferFiltersEnabled = [] {
         const char* e = getenv("LINGODB_FILTER_BUFFER");
         return !(e && e[0] == '0'); // on by default; LINGODB_FILTER_BUFFER=0 disables
      }();
      if (bufferFiltersEnabled) {
         double selThreshold = 0.5;
         if (const char* t = getenv("LINGODB_FILTER_BUFFER_SEL")) selThreshold = atof(t);
         int filterBufCount = 0;
         std::vector<subop::FilterOp> filterOps;
         getOperation()->walk([&](subop::FilterOp f) { filterOps.push_back(f); });
         for (auto filterOp : filterOps) {
            if (filterBufCount >= 4) break;
            // Need a selectivity estimate (propagated from RelAlg). No attr -> leave inline.
            auto selAttr = filterOp->getAttrOfType<mlir::FloatAttr>("selectivity");
            if (!selAttr || selAttr.getValueAsDouble() > selThreshold) continue;
            // Keep the prototype to top-level pipeline filters: a filter inside a
            // nested_map (correlated subquery / join body) needs the parent-tuple
            // combine the join path does, and may sit under a growing fan-out.
            if (filterOp->getParentOfType<subop::NestedMapOp>()) continue;
            // Same marker-reorder hazard as joins: skip if it feeds a scatter.
            {
               bool feedsScatter = false;
               std::function<void(mlir::Operation*)> findScatter = [&](mlir::Operation* o) {
                  if (feedsScatter) return;
                  if (mlir::isa<subop::ScatterOp>(o)) {
                     feedsScatter = true;
                     return;
                  }
                  for (auto res : o->getResults())
                     if (mlir::isa<tuples::TupleStreamType>(res.getType()))
                        for (auto* user : res.getUsers()) findScatter(user);
               };
               for (auto* user : filterOp->getUsers()) findScatter(user);
               if (feedsScatter) continue;
            }
            // Live columns at the filter = created upstream AND used downstream.
            std::unordered_set<tuples::Column*> usedColumns, requiredColumns;
            for (auto* user : filterOp->getUsers()) getRecursivelyUsedColumns(usedColumns, user);
            getRequired(requiredColumns, usedColumns, filterOp.getOperation());
            // Columns created downstream of the filter are not available at the
            // buffering point (recomputed after the drain) -- exclude them.
            std::unordered_set<tuples::Column*> downstreamCreated;
            std::function<void(mlir::Operation*)> collectDownstream = [&](mlir::Operation* o) {
               const auto& created = subop::ColumnCreationAnalysis::getCreatedColumnsForOp(o);
               downstreamCreated.insert(created.begin(), created.end());
               for (auto res : o->getResults())
                  if (mlir::isa<tuples::TupleStreamType>(res.getType()))
                     for (auto* user : res.getUsers()) collectDownstream(user);
            };
            for (auto* user : filterOp->getUsers()) collectDownstream(user);

            llvm::SmallVector<mlir::Attribute> attrs;
            auto& colManager = filterOp.getContext()->getLoadedDialect<tuples::TupleStreamDialect>()->getColumnManager();
            for (auto* x : requiredColumns) {
               if (downstreamCreated.contains(x)) continue;
               attrs.push_back(colManager.createRef(x));
            }
            if (attrs.empty()) continue;
            mlir::OpBuilder builder(&getContext());
            builder.setInsertionPointAfter(filterOp);
            auto bufferingOp = builder.create<subop::BufferingOp>(filterOp->getLoc(), filterOp.getResult(), builder.getArrayAttr(attrs));
            filterOp.getResult().replaceAllUsesExcept(bufferingOp.getResult(), bufferingOp);
            // Top-level filter (we bailed on any filter inside a nested_map above) -> the sink is a
            // single convergent lane-wave, so the warp-buffer offset can live in registers (advanced
            // by a ballot at the drain) rather than a shared-memory counter. See BufferingLowering.
            bufferingOp->setAttr("subop_warp_uniform_fill", builder.getUnitAttr());
            filterBufCount++;
         }
      }
   }
};
} // end anonymous namespace

std::unique_ptr<mlir::Pass>
subop::createInsertGPUWarpBuffersPass() { return std::make_unique<InsertGPUWarpBuffersPass>(); }
