// Lowering patterns for result tables (query output): create, materialize, thread-local merge, set_result.
#include "../Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

class MaterializeTableLowering : public SubOpTupleStreamConsumerConversionPattern<subop::MaterializeOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::MaterializeOp>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::MaterializeOp materializeOp) const override {
      if (!mlir::isa<subop::ResultTableType>(materializeOp.getState().getType())) return failure();
      return success();
   }

   void rewrite(subop::MaterializeOp materializeOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto stateType = mlir::cast<subop::ResultTableType>(materializeOp.getState().getType());
      mlir::Value loaded = rewriter.create<util::LoadOp>(materializeOp->getLoc(), adaptor.getState());
      auto columnBuilders = rewriter.create<util::UnPackOp>(materializeOp->getLoc(), loaded);
      for (size_t i = 0; i < stateType.getMembers().getMembers().size(); i++) {
         auto attribute = materializeOp.getMapping().getColumnRef(stateType.getMembers().getMembers()[i]);
         auto val = mapping.resolve(materializeOp, attribute);
         auto asArrayBuilder = rewriter.create<arrow::BuilderFromPtr>(materializeOp->getLoc(), columnBuilders.getResult(i));
         rewriter.create<db::AppendArrowOp>(materializeOp->getLoc(), asArrayBuilder, val);
      }
      rewriter.eraseOp(materializeOp);
   }
};

class MergeThreadLocalResultTable : public SubOpConversionPattern<subop::MergeOp> {
   public:
   using SubOpConversionPattern<subop::MergeOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::MergeOp mergeOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      if (!mlir::isa<subop::ResultTableType>(mergeOp.getType())) return mlir::failure();
      auto ptrType = util::RefType::get(getContext(), IntegerType::get(getContext(), 8));
      auto loc = mergeOp->getLoc();
      mlir::func::FuncOp combineFn;
      static size_t id = 0;
      ModuleOp parentModule = mergeOp->getParentOfType<ModuleOp>();

      rewriter.atStartOf(parentModule.getBody(), [&](SubOpRewriter& rewriter) {
         combineFn = rewriter.create<mlir::func::FuncOp>(parentModule.getLoc(), "result_table_merge" + std::to_string(id++), mlir::FunctionType::get(getContext(), TypeRange({ptrType, ptrType}), TypeRange()));
      });
      {
         auto* funcBody = new Block;
         Value left = funcBody->addArgument(ptrType, loc);
         Value right = funcBody->addArgument(ptrType, loc);
         combineFn.getBody().push_back(funcBody);
         rewriter.atStartOf(funcBody, [&](SubOpRewriter& rewriter) {
            auto leftPtr = rewriter.create<util::GenericMemrefCastOp>(loc, typeConverter->convertType(mergeOp.getType()), left);
            auto rightPtr = rewriter.create<util::GenericMemrefCastOp>(loc, typeConverter->convertType(mergeOp.getType()), right);
            auto leftLoaded = rewriter.create<util::LoadOp>(loc, leftPtr);
            auto rightLoaded = rewriter.create<util::LoadOp>(loc, rightPtr);
            auto leftBuilders = rewriter.create<util::UnPackOp>(loc, leftLoaded);
            auto rightBuilders = rewriter.create<util::UnPackOp>(loc, rightLoaded);
            llvm::SmallVector<mlir::Value> results;
            for (size_t i = 0; i < leftBuilders.getNumResults(); i++) {
               rt::ArrowColumnBuilder::merge(rewriter, loc)({leftBuilders.getResults()[i], rightBuilders.getResults()[i]});
               results.push_back(leftBuilders.getResults()[i]);
            }
            auto packed = rewriter.create<util::PackOp>(loc, results);
            rewriter.create<util::StoreOp>(loc, packed, leftPtr, mlir::Value());
            rewriter.create<mlir::func::ReturnOp>(loc);
         });
      }

      Value combineFnPtr = rewriter.create<mlir::func::ConstantOp>(loc, combineFn.getFunctionType(), SymbolRefAttr::get(rewriter.getStringAttr(combineFn.getSymName())));

      mlir::Value merged = rt::ThreadLocal::merge(rewriter, mergeOp->getLoc())(mlir::ValueRange{adaptor.getThreadLocal(), combineFnPtr})[0];
      merged = rewriter.create<util::GenericMemrefCastOp>(mergeOp->getLoc(), typeConverter->convertType(mergeOp.getType()), merged);
      rewriter.replaceOp(mergeOp, merged);
      return mlir::success();
   }
};

class CreateFromResultTableLowering : public SubOpConversionPattern<subop::CreateFrom> {
   using SubOpConversionPattern<subop::CreateFrom>::SubOpConversionPattern;
   LogicalResult matchAndRewrite(subop::CreateFrom createOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto resultTableType = mlir::dyn_cast<subop::ResultTableType>(createOp.getState().getType());
      if (!resultTableType) return failure();
      mlir::Value loaded = rewriter.create<util::LoadOp>(createOp->getLoc(), adaptor.getState());
      auto columnBuilders = rewriter.create<util::UnPackOp>(createOp->getLoc(), loaded);
      auto loc = createOp->getLoc();
      mlir::Value table = rt::ArrowTable::createEmpty(rewriter, loc)({})[0];
      for (auto i = 0ul; i < columnBuilders.getNumResults(); i++) {
         auto columnBuilder = columnBuilders.getResult(i);
         auto column = rt::ArrowColumnBuilder::finish(rewriter, loc)({columnBuilder})[0];
         mlir::Value columnName = rewriter.create<util::CreateConstVarLen>(loc, util::VarLen32Type::get(getContext()), mlir::cast<mlir::StringAttr>(createOp.getColumns()[i]));
         table = rt::ArrowTable::addColumn(rewriter, loc)({table, columnName, column})[0];
      }
      rewriter.replaceOp(createOp, table);
      return success();
   }
};

class CreateTableLowering : public SubOpConversionPattern<subop::GenericCreateOp> {
   std::string arrowDescrFromType(mlir::Type type) const {
      if (type.isIndex()) {
         return "int[64]";
      } else if (isIntegerType(type, 1)) {
         return "bool";
      } else if (auto intWidth = getIntegerWidth(type, false)) {
         return "int[" + std::to_string(intWidth) + "]";
      } else if (auto uIntWidth = getIntegerWidth(type, true)) {
         return "uint[" + std::to_string(uIntWidth) + "]";
      } else if (auto floatType = mlir::dyn_cast_or_null<mlir::FloatType>(type)) {
         return "float[" + std::to_string(floatType.getWidth()) + "]";
      } else if (auto decimalType = mlir::dyn_cast_or_null<db::DecimalType>(type)) {
         auto prec = std::min(decimalType.getP(), 38);
         return "decimal[" + std::to_string(prec) + "," + std::to_string(decimalType.getS()) + "]";
      } else if (auto dateType = mlir::dyn_cast_or_null<db::DateType>(type)) {
         return dateType.getUnit() == db::DateUnitAttr::day ? "date[32]" : "date[64]";
      } else if (auto timestampType = mlir::dyn_cast_or_null<db::TimestampType>(type)) {
         return "timestamp[" + std::to_string(static_cast<uint32_t>(timestampType.getUnit())) + "]";
      } else if (auto intervalType = mlir::dyn_cast_or_null<db::IntervalType>(type)) {
         if (intervalType.getUnit() == db::IntervalUnitAttr::months) {
            return "interval_months";
         } else {
            return "interval_daytime";
         }
      } else if (mlir::isa<db::StringType>(type)) {
         return "string";
      } else if (auto charType = mlir::dyn_cast_or_null<db::CharType>(type)) {
         if (charType.getLen() <= 1) {
            return "fixed_sized[4]";
         } else {
            return "string";
         }
      }
      assert(false);
      return "";
   }

   public:
   using SubOpConversionPattern<subop::GenericCreateOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::GenericCreateOp createOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      if (!mlir::isa<subop::ResultTableType>(createOp.getType())) return failure();
      auto& memberManager = getContext()->getOrLoadDialect<subop::SubOperatorDialect>()->getMemberManager();
      auto tableType = mlir::cast<subop::ResultTableType>(createOp.getType());
      std::string descr;
      llvm::SmallVector<mlir::Value> columnBuilders;
      auto loc = createOp->getLoc();
      auto members = tableType.getMembers().getMembers();
      for (auto m : members) {
         auto type = memberManager.getType(m);
         auto baseType = getBaseType(type);
         mlir::Value typeDescr = rewriter.create<util::CreateConstVarLen>(loc, util::VarLen32Type::get(getContext()), arrowDescrFromType(baseType));
         Value columnBuilder = rt::ArrowColumnBuilder::create(rewriter, loc)({typeDescr})[0];
         columnBuilders.push_back(columnBuilder);
      }
      mlir::Value tpl = rewriter.create<util::PackOp>(createOp->getLoc(), columnBuilders);
      auto tplSize = rewriter.create<util::SizeOfOp>(createOp->getLoc(), rewriter.getIndexType(), tpl.getType());
      mlir::Value ref = rt::ExecutionContext::allocStateRaw(rewriter, loc)({tplSize})[0];
      ref = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(tpl.getType()), ref);
      rewriter.create<util::StoreOp>(createOp->getLoc(), tpl, ref, mlir::Value());
      rewriter.replaceOp(createOp, ref);
      return mlir::success();
   }
};

class SetResultOpLowering : public SubOpConversionPattern<subop::SetResultOp> {
   public:
   using SubOpConversionPattern<subop::SetResultOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::SetResultOp op, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      mlir::Value idVal = rewriter.create<mlir::arith::ConstantIntOp>(op->getLoc(), op.getResultId(), mlir::IntegerType::get(rewriter.getContext(), 32));
      lingodb::compiler::runtime::ExecutionContext::setResult(rewriter, op->getLoc())({idVal, adaptor.getState()});
      rewriter.eraseOp(op);
      return mlir::success();
   }
};

void populateResultTablePatterns(PatternRegistrar& patterns) {
   patterns.add<SetResultOpLowering>();
   patterns.add<CreateTableLowering>();
   patterns.add<MaterializeTableLowering>();
   patterns.add<CreateFromResultTableLowering>();
   patterns.add<MergeThreadLocalResultTable>();
}
} // namespace lingodb::compiler::subop_to_cf
