// Lowering patterns for scans of and gathers from external tables.
#include "../Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

class TableRefGatherOpLowering : public SubOpTupleStreamConsumerConversionPattern<subop::GatherOp, 2> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::GatherOp, 2>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::GatherOp gatherOp) const override {
      auto refType = gatherOp.getRef().getColumn().type;
      if (!mlir::isa<subop::TableEntryRefType>(refType)) { return failure(); }
      return success();
   }

   void rewrite(subop::GatherOp gatherOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto refType = gatherOp.getRef().getColumn().type;
      auto columns = mlir::cast<subop::TableEntryRefType>(refType).getMembers();
      auto tableRefVal = mapping.resolve(gatherOp, gatherOp.getRef());
      llvm::SmallVector<mlir::Value> unpacked;
      rewriter.createOrFold<util::UnPackOp>(unpacked, gatherOp->getLoc(), tableRefVal);
      auto currRow = unpacked[0];
      llvm::SmallVector<mlir::Value> unPackedColumns;
      rewriter.createOrFold<util::UnPackOp>(unPackedColumns, gatherOp->getLoc(), unpacked[1]);
      for (size_t i = 0; i < columns.getMembers().size(); i++) {
         auto c = columns.getMembers()[i];
         if (gatherOp.getMapping().hasMember(c)) {
            auto columnDefAttr = gatherOp.getMapping().getColumnDef(c);
            auto colArray = unPackedColumns[i];
            auto type = columnDefAttr.getColumn().type;
            //todo: use MLIR interfaces to get the "right" operation for loading a certain type from an arrow array?
            mlir::Value loaded = rewriter.create<db::LoadArrowOp>(gatherOp->getLoc(), type, colArray, currRow);
            mapping.define(columnDefAttr, loaded);
         }
      }
      rewriter.replaceTupleStream(gatherOp, mapping);
   }
};

class ScanRefsTableLowering : public SubOpConversionPattern<subop::ScanRefsOp> {
   public:
   using SubOpConversionPattern<subop::ScanRefsOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanRefsOp scanOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto tableType = mlir::dyn_cast_or_null<subop::TableType>(scanOp.getState().getType());
      if (!tableType) return failure();
      auto& memberManager = getContext()->getOrLoadDialect<subop::SubOperatorDialect>()->getMemberManager();
      auto loc = scanOp->getLoc();
      auto refType = mlir::cast<subop::TableEntryRefType>(scanOp.getRef().getColumn().type);
      std::string memberMapping = "[";
      llvm::SmallVector<mlir::Type> accessedColumnTypes;
      auto members = refType.getMembers();
      for (auto m : members.getMembers()) {
         auto type = memberManager.getType(m);
         auto name = memberManager.getName(m);
         accessedColumnTypes.push_back(type);
         if (memberMapping.length() > 1) {
            memberMapping += ",";
         }
         memberMapping += "\"" + name + "\"";
      }
      memberMapping += "]";
      mlir::Value memberMappingValue = rewriter.create<util::CreateConstVarLen>(scanOp->getLoc(), util::VarLen32Type::get(rewriter.getContext()), memberMapping);
      mlir::Value iterator = rt::DataSourceIteration::init(rewriter, scanOp->getLoc())({adaptor.getState(), memberMappingValue})[0];
      ColumnMapping mapping;

      auto* ctxt = rewriter.getContext();
      auto i16T = mlir::IntegerType::get(rewriter.getContext(), 16);
      auto i32T = mlir::IntegerType::get(rewriter.getContext(), 32);
      auto recordBatchInfoRepr = mlir::TupleType::get(ctxt, {i32T, i32T, util::RefType::get(i16T), util::RefType::get(arrow::ArrayType::get(ctxt))});
      ModuleOp parentModule = scanOp->getParentOfType<ModuleOp>();
      mlir::func::FuncOp funcOp;
      static size_t funcIds;
      auto ptrType = util::RefType::get(getContext(), IntegerType::get(getContext(), 8));
      rewriter.atStartOf(parentModule.getBody(), [&](SubOpRewriter& rewriter) {
         funcOp = rewriter.create<mlir::func::FuncOp>(parentModule.getLoc(), "scan_func" + std::to_string(funcIds++), mlir::FunctionType::get(getContext(), TypeRange{ptrType, ptrType}, TypeRange()));
      });
      auto* funcBody = new Block;
      mlir::Value recordBatchPointer = funcBody->addArgument(ptrType, loc);
      mlir::Value contextPtr = funcBody->addArgument(ptrType, loc);
      funcOp.getBody().push_back(funcBody);
      auto ptr = rewriter.storeStepRequirements(scanOp.getState());
      rewriter.atStartOf(funcBody, [&](SubOpRewriter& rewriter) {
         rewriter.loadStepRequirements(contextPtr, typeConverter, scanOp.getState());
         recordBatchPointer = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(getContext(), recordBatchInfoRepr), recordBatchPointer);
         mlir::Value end = rewriter.create<util::LoadElementOp>(loc, i32T, recordBatchPointer, 0);
         mlir::Value globalOffset = rewriter.create<util::LoadElementOp>(loc, i32T, recordBatchPointer, 1);
         globalOffset = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), globalOffset);
         mlir::Value selVecPtr;
         if (tableType.getFiltered()) {
            selVecPtr = rewriter.create<util::LoadElementOp>(loc, util::RefType::get(i16T), recordBatchPointer, 2);
         }
         mlir::Value ptrToColumns = rewriter.create<util::LoadElementOp>(loc, util::RefType::get(arrow::ArrayType::get(ctxt)), recordBatchPointer, 3);
         llvm::SmallVector<mlir::Value> arrays;
         for (size_t i = 0; i < accessedColumnTypes.size(); i++) {
            auto ci = rewriter.create<mlir::arith::ConstantIndexOp>(loc, i);
            auto array = rewriter.create<util::LoadOp>(loc, ptrToColumns, ci);
            arrays.push_back(array);
         }
         auto arraysVal = rewriter.create<util::PackOp>(loc, arrays);
         auto start = rewriter.create<mlir::arith::ConstantIntOp>(loc, 0, 32);
         auto c1 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 32);
         auto forOp2 = rewriter.create<mlir::scf::ForOp>(loc, start, end, c1, mlir::ValueRange{});
         rewriter.atStartOf(forOp2.getBody(), [&](SubOpRewriter& rewriter) {
            mlir::Value index = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), forOp2.getInductionVar());
            if (tableType.getFiltered()) {
               auto idx = rewriter.create<util::LoadOp>(loc, selVecPtr, index);
               mlir::Value idx64 = rewriter.create<mlir::arith::ExtUIOp>(loc, rewriter.getI64Type(), idx);
               index = rewriter.create<mlir::arith::IndexCastOp>(loc, rewriter.getIndexType(), idx64);
            }
            auto withOffset = rewriter.create<mlir::arith::AddIOp>(loc, index, globalOffset);
            auto currentRecord = rewriter.create<util::PackOp>(loc, mlir::ValueRange{withOffset, arraysVal});
            mapping.define(scanOp.getRef(), currentRecord);
            rewriter.replaceTupleStream(scanOp, mapping);
         });
         rewriter.create<mlir::func::ReturnOp>(loc);
      });
      Value functionPointer = rewriter.create<mlir::func::ConstantOp>(loc, funcOp.getFunctionType(), SymbolRefAttr::get(rewriter.getStringAttr(funcOp.getSymName())));
      Value parallelConst = rewriter.create<mlir::arith::ConstantIntOp>(loc, scanOp->hasAttr("parallel"), rewriter.getI1Type());
      rt::DataSourceIteration::iterate(rewriter, scanOp->getLoc())({iterator, parallelConst, functionPointer, ptr});
      return success();
   }
};

class GetExternalTableLowering : public SubOpConversionPattern<subop::GetExternalOp> {
   public:
   using SubOpConversionPattern<subop::GetExternalOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::GetExternalOp op, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      if (!mlir::isa<subop::TableType>(op.getType())) return failure();
      mlir::Value description = rewriter.create<util::CreateConstVarLen>(op->getLoc(), util::VarLen32Type::get(rewriter.getContext()), op.getDescrAttr());
      rewriter.replaceOp(op, rt::DataSource::get(rewriter, op->getLoc())({description})[0]);
      return mlir::success();
   }
};

void populateTablePatterns(PatternRegistrar& patterns) {
   patterns.add<GetExternalTableLowering>();
   patterns.add<ScanRefsTableLowering>();
   patterns.add<TableRefGatherOpLowering>();
}
} // namespace lingodb::compiler::subop_to_cf
