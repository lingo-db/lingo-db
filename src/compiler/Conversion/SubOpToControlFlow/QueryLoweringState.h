// Lowering state shared by all execution steps of one query (execution group): what one step's
// lowering records for a later step's.
#pragma once
#include "GpuTarget.h"

namespace lingodb::compiler::subop_to_cf {
// Per-query (execution-group) info for a persistent kernel-local handle, recorded when its
// CPU create_kernel_local step is lowered and read when the consuming GPU steps are lowered.
// Keyed by the original kernel-local handle SSA value (the create step's result), which is stable
// across the separate per-step rewriters. Marker layout per slot: [marker:8 bytes][state:stateSize].
struct KernelLocalLoweringInfo {
   subop::KernelLocalityLvl locality;
   mlir::Type wrappedType; // the unwrapped state type
   // Element type used to (lazily, in the consuming kernel) construct a slot:
   //  - Buffer  -> the buffer's storage element type (sizeof => GrowingBuffer entry typeSize)
   //  - Fragment-> the hashtable entry type        (sizeof => PreAggregationHTFrag typeSize)
   //  - SimpleState -> null: a zeroed slot IS the identity (sum) initial state, so no construct.
   mlir::Type constructElementType;
   int64_t heapMaxElements = 0; // HeapType only: bound passed to HeapConstruct
};

// Each step is lowered by its own SubOpRewriter; information that one step produces for a later
// one lives here. Created by the pass per execution group and destroyed with it (the MLIRContext
// is still alive then, so owned IR can be freed safely).
class QueryLoweringState {
   public:
   // Persistent kernel-local handles: recorded when the CPU create_kernel_local step is lowered
   // (CreateKernelLocalOpLoweringCPU), read when the consuming GPU steps resolve their slots.
   llvm::DenseMap<mlir::Value, KernelLocalLoweringInfo> kernelLocalInfos;

   // TopK comparator threading: the CreateHeapOp (a CPU step) carries the spaceship comparator
   // region, but the GPU insert/merge/sort kernels live in other steps. Keyed by the "topk_id"
   // stamped in RelAlgToSubOp, CreateHeapLowering captures a clone of the CreateHeapOp (owning the
   // comparator region), and the GPU patterns rebuild it once per gpu.module as a device function.
   void captureHeapComparator(int64_t topkId, subop::CreateHeapOp heapOp) {
      auto* cloned = heapOp.getOperation()->clone();
      heapCloneHolder.push_back(cloned);
      heapComparators[topkId] = mlir::cast<subop::CreateHeapOp>(cloned);
   }
   // A fresh clone of the captured CreateHeapOp (its region is consumed when inlined), owned here.
   subop::CreateHeapOp cloneHeapComparator(int64_t topkId) {
      assert(heapComparators.count(topkId) && "heap comparator not captured (CreateHeapLowering must run first)");
      auto* cloned = heapComparators[topkId].getOperation()->clone();
      heapCloneHolder.push_back(cloned);
      return mlir::cast<subop::CreateHeapOp>(cloned);
   }

   // Table scans that run on the GPU, as (data source description, scanned members as a JSON
   // array) -- the arguments the scan passes to the runtime. The pass publishes them on the module
   // (subop::gpuTableScansAttrName) so the columns can be uploaded before the clock starts.
   // GetExternalTableLowering records each table's description under its lowered data source.
   llvm::DenseMap<mlir::Value, std::string> tableDescriptions;
   std::vector<std::pair<std::string, std::string>> gpuTableScans;

   private:
   mlir::Block heapCloneHolder; // owns the cloned CreateHeapOps
   llvm::DenseMap<int64_t, subop::CreateHeapOp> heapComparators;
};
} // namespace lingodb::compiler::subop_to_cf
