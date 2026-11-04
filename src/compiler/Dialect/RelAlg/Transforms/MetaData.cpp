#include "lingodb/catalog/Catalog.h"
#include "lingodb/compiler/Dialect/DB/IR/DBOps.h"
#include "lingodb/compiler/Dialect/RelAlg/ColumnSet.h"
#include "lingodb/compiler/Dialect/RelAlg/FunctionalDependencies.h"
#include "lingodb/compiler/Dialect/RelAlg/IR/RelAlgOps.h"
#include "lingodb/compiler/Dialect/RelAlg/Passes.h"

#include <lingodb/catalog/TableCatalogEntry.h>

namespace {
using namespace lingodb::compiler::dialect;

class AttachMetaData : public mlir::PassWrapper<AttachMetaData, mlir::OperationPass<mlir::func::FuncOp>> {
   virtual llvm::StringRef getArgument() const override { return "relalg-attach-meta-data"; }
   lingodb::catalog::Catalog& catalog;

   public:
   MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AttachMetaData)
   AttachMetaData(lingodb::catalog::Catalog& catalog) : catalog(catalog) {}
   void runOnOperation() override {
      getOperation().walk([&](relalg::BaseTableOp op) {
         if (auto relation = catalog.getTypedEntry<lingodb::catalog::TableCatalogEntry>(op.getTableIdentifier().str())) {
            op->setAttr("meta", relalg::TableMetaDataAttr::get(&getContext(), std::dynamic_pointer_cast<lingodb::catalog::TableMetaDataProvider>(relation.value())));
         }
      });
   }
};
class DetachMetaData : public mlir::PassWrapper<DetachMetaData, mlir::OperationPass<mlir::func::FuncOp>> {
   virtual llvm::StringRef getArgument() const override { return "relalg-detach-meta-data"; }

   public:
   MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DetachMetaData)
   void runOnOperation() override {
      getOperation().walk([&](relalg::BaseTableOp op) {
         op->removeAttr("meta");
      });
   }
};
// Stamp `buildKeyUnique` on a join op when its build-side join keys are a
// duplicate-free key of the build input (=> each probe yields <=1 match). Runs
// while meta is attached so FunctionalDependencies has the primary key, and
// after join-impl selection so leftHash/rightHash are set. The build side and
// keys mirror the RelAlgToSubOp join lowering: inner/full-outer build on the
// left; semi/anti/mark/outer/single build on the right (non-reverse) or left
// (reverse). The attr persists to RelAlgToSubOp, which stamps the produced
// scan_list `single_match` (the GPU buffering gate).
class StampSingleMatch : public mlir::PassWrapper<StampSingleMatch, mlir::OperationPass<mlir::func::FuncOp>> {
   virtual llvm::StringRef getArgument() const override { return "relalg-stamp-single-match"; }

   public:
   MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StampSingleMatch)
   void runOnOperation() override {
      getOperation().walk([&](Operator op) {
         auto* operation = op.getOperation();
         auto leftHash = operation->getAttrOfType<mlir::ArrayAttr>("leftHash");
         auto rightHash = operation->getAttrOfType<mlir::ArrayAttr>("rightHash");
         if (!leftHash || !rightHash) return; // cross product / no equi keys
         bool reverse = operation->hasAttr("reverseSides");
         mlir::Value build;
         mlir::ArrayAttr buildKeys;
         if (mlir::isa<relalg::InnerJoinOp, relalg::FullOuterJoinOp>(operation)) {
            build = operation->getOperand(0);
            buildKeys = leftHash;
         } else if (mlir::isa<relalg::SemiJoinOp, relalg::MarkJoinOp, relalg::AntiSemiJoinOp, relalg::OuterJoinOp, relalg::SingleJoinOp>(operation)) {
            build = reverse ? operation->getOperand(0) : operation->getOperand(1);
            buildKeys = reverse ? leftHash : rightHash;
         } else {
            return;
         }
         auto buildOp = mlir::dyn_cast_or_null<Operator>(build.getDefiningOp());
         if (!buildOp) return;
         auto keyCols = relalg::ColumnSet::fromArrayAttr(buildKeys);
         if (keyCols.empty()) return;
         if (buildOp.getFDs().isDuplicateFreeKey(keyCols)) {
            operation->setAttr("buildKeyUnique", mlir::UnitAttr::get(operation->getContext()));
         }
      });
   }
};
} // end anonymous namespace

std::unique_ptr<mlir::Pass> relalg::createAttachMetaDataPass(catalog::Catalog& catalog) { return std::make_unique<AttachMetaData>(catalog); }
std::unique_ptr<mlir::Pass> relalg::createDetachMetaDataPass() { return std::make_unique<DetachMetaData>(); }
std::unique_ptr<mlir::Pass> relalg::createStampSingleMatchPass() { return std::make_unique<StampSingleMatch>(); }
