#include "lingodb/compiler/Dialect/SubOperator/SubOperatorOps.h"
#include "lingodb/compiler/Dialect/SubOperator/Transforms/Passes.h"

#include "mlir/IR/BuiltinOps.h"
namespace {
using namespace lingodb::compiler::dialect;

// The GPU lowering compiles a heap's comparator, the region of its CreateHeapOp, into the kernels
// that insert into, merge and sort the heap. Those end up in other execution steps than the
// CreateHeapOp, so the ops of one heap share an id ("topk_id") that the later passes carry along
// and the lowering looks the comparator up by. It is assigned here, first in the GPU pipeline,
// while the materialize and the scan still use the heap's value directly.
class TagHeapOpsPass : public mlir::PassWrapper<TagHeapOpsPass, mlir::OperationPass<mlir::ModuleOp>> {
   public:
   MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TagHeapOpsPass)
   virtual llvm::StringRef getArgument() const override { return "subop-tag-heap-ops"; }

   void runOnOperation() override {
      mlir::Builder builder(&getContext());
      int64_t nextId = 0;
      getOperation().walk([&](subop::CreateHeapOp createHeapOp) {
         auto id = builder.getI64IntegerAttr(nextId++);
         createHeapOp->setAttr("topk_id", id);
         for (auto* user : createHeapOp.getRes().getUsers()) {
            if (mlir::isa<subop::MaterializeOp, subop::ScanOp>(user)) {
               user->setAttr("topk_id", id);
            }
         }
      });
   }
};
} // end anonymous namespace

std::unique_ptr<mlir::Pass>
subop::createTagHeapOpsPass() { return std::make_unique<TagHeapOpsPass>(); }
