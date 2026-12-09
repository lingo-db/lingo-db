// Result tables: creation (CPU/GPU column builders), materialization, merge, set_result.
#include "../DeviceFunctions.h"
#include "../Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

bool feedsResultTableOneToOne(mlir::Value stream) {
   while (true) {
      if (!stream.hasOneUse()) return false;
      mlir::Operation* user = *stream.getUsers().begin();
      if (auto materializeOp = mlir::dyn_cast<subop::MaterializeOp>(user)) return mlir::isa<subop::ResultTableType>(materializeOp.getState().getType());
      if (!mlir::isa<subop::GatherOp, subop::MapOp, subop::RenamingOp>(user)) return false;
      stream = user->getResult(0);
   }
}

// Whether a lowered result-table state is one that a GPU step built. On the device, and in the host
// copy that comes back from it, the table is an opaque struct of the device runtime (ref<i8>: a
// GpuResultTable, or the flat array of column builders); a host-built table is a tuple of
// column-builder refs. The patterns here run on both sides of the move, in GPU and CPU steps, so
// the lowered type is what tells the two apart.
namespace {
bool isDeviceResultTable(mlir::Value loweredState) {
   return mlir::cast<util::RefType>(loweredState.getType()).getElementType().isInteger(8);
}
} // namespace

class MaterializeTableLowering : public SubOpTupleStreamConsumerConversionPattern<subop::MaterializeOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::MaterializeOp>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::MaterializeOp materializeOp) const override {
      if (!mlir::isa<subop::ResultTableType>(materializeOp.getState().getType())) return failure();
      return success();
   }

   void rewrite(subop::MaterializeOp materializeOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto stateType = mlir::cast<subop::ResultTableType>(materializeOp.getState().getType());
      auto loc = materializeOp.getLoc();
      auto members = stateType.getMembers().getMembers();

      const bool isGPUPath = isDeviceResultTable(adaptor.getState());

      if (isGPUPath && kGpuRowIndexedResultTable) {
         // State is a device GpuResultTable. The row gets one index for all columns: its sorted
         // position when the sorted read-out sets one, else a newly reserved row. The runtime points
         // one cursor per column at it, and each column's append writes through its cursor.
         const size_t numColumns = members.size();
         mlir::Value cursors;
         rewriter.atStartOf(rewriter.getGPUKernelBody(), [&](SubOpRewriter& rewriter) {
            mlir::Value words = rewriter.create<arith::ConstantIndexOp>(loc, numColumns * gpuResultCursorSize / sizeof(uint64_t));
            cursors = rewriter.create<util::AllocaOp>(loc, util::RefType::get(rewriter.getI64Type()), words);
         });
         mlir::Value cursorsI8 = rewriter.create<util::GenericMemrefCastOp>(loc, rewriter.getI8PtrType(), cursors);
         mlir::Value numColumnsI32 = rewriter.create<arith::ConstantIntOp>(loc, numColumns, 32);
         if (mlir::Value rowIndex = rewriter.sortedViewEmit.rowIndex) {
            mlir::Value rowI64 = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI64Type(), rowIndex);
            rewriter.create<mlir::func::CallOp>(loc, deviceFns(rewriter).gpuResultRowAt(), mlir::ValueRange{adaptor.getState(), rowI64, cursorsI8, numColumnsI32});
         } else {
            rewriter.create<mlir::func::CallOp>(loc, deviceFns(rewriter).reserveGpuResultRow(), mlir::ValueRange{adaptor.getState(), cursorsI8, numColumnsI32});
         }
         rewriter.sortedViewEmit.rowIndex = {};
         rewriter.sortedViewEmit.parallelMaterialize = false;
         for (size_t i = 0; i < numColumns; i++) {
            auto attribute = materializeOp.getMapping().getColumnRef(members[i]);
            auto val = mapping.resolve(materializeOp, attribute);
            mlir::Value offset = rewriter.create<arith::ConstantIndexOp>(loc, i * gpuResultCursorSize);
            mlir::Value cursor = rewriter.create<util::ArrayElementPtrOp>(loc, rewriter.getI8PtrType(), cursorsI8, offset);
            auto asArrayBuilder = rewriter.create<arrow::BuilderFromPtr>(loc, cursor);
            rewriter.create<db::AppendArrowOp>(loc, asArrayBuilder, val);
         }
      } else if (isGPUPath) {
         // State is the device copy of a GpuResultBuilders table. Each warp appends to its own builder
         // (warps beyond their number share one), as cudaRT's reserveGpuResultRow with builders. The
         // appender is warp-cooperative and in lane order, so on the sorted path, where warp w owns
         // the w-th contiguous range of rows, concatenating the builders in order keeps the order.
         mlir::Value tsz = rewriter.create<arith::ConstantIndexOp>(loc, gpuColumnBuilderSize);
         mlir::Value buildersRef = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(rewriter.getI8PtrType()), adaptor.getState());
         mlir::Value builders = rewriter.create<util::LoadOp>(loc, buildersRef);
         mlir::Value numBuildersPtr = rewriter.create<util::ArrayElementPtrOp>(loc, rewriter.getI8PtrType(), adaptor.getState(), rewriter.create<arith::ConstantIndexOp>(loc, sizeof(void*)));
         mlir::Value numBuildersRef = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(rewriter.getI32Type()), numBuildersPtr);
         mlir::Value numBuilders = rewriter.create<arith::IndexCastUIOp>(loc, rewriter.getIndexType(), rewriter.create<util::LoadOp>(loc, numBuildersRef));
         mlir::Value globalId = rewriter.create<mlir::gpu::GlobalIdOp>(loc, mlir::gpu::Dimension::x);
         mlir::Value warp = rewriter.create<arith::DivUIOp>(loc, globalId, rewriter.create<arith::ConstantIndexOp>(loc, kGpuWarpSize));
         mlir::Value warpSlot = rewriter.create<arith::RemUIOp>(loc, warp, numBuilders);
         // The row lock on the warp's builder of the first column keeps the slots it reserves at the
         // same position in every column, also when warps share a builder.
         mlir::Value rowLockBuilder = rewriter.create<util::ArrayElementPtrOp>(
            loc, rewriter.getI8PtrType(), builders, rewriter.create<arith::MulIOp>(loc, warpSlot, tsz));
         rewriter.create<mlir::func::CallOp>(loc, deviceFns(rewriter).lockGpuResultRow(), mlir::ValueRange{rowLockBuilder});
         for (size_t i = 0; i < members.size(); i++) {
            auto attribute = materializeOp.getMapping().getColumnRef(members[i]);
            auto val = mapping.resolve(materializeOp, attribute);
            mlir::Value colBase = rewriter.create<arith::MulIOp>(loc, rewriter.create<arith::ConstantIndexOp>(loc, i), numBuilders);
            mlir::Value builderIdx = rewriter.create<arith::AddIOp>(loc, colBase, warpSlot);
            mlir::Value offset = rewriter.create<arith::MulIOp>(loc, builderIdx, tsz);
            mlir::Value builderPtr = rewriter.create<util::ArrayElementPtrOp>(
               loc, rewriter.getI8PtrType(), builders, offset);
            auto asArrayBuilder = rewriter.create<arrow::BuilderFromPtr>(loc, builderPtr);
            rewriter.create<db::AppendArrowOp>(loc, asArrayBuilder, val);
         }
         rewriter.create<mlir::func::CallOp>(loc, deviceFns(rewriter).unlockGpuResultRow(), mlir::ValueRange{rowLockBuilder});
         rewriter.sortedViewEmit.parallelMaterialize = false; // consumed
      } else {
         mlir::Value loaded = rewriter.create<util::LoadOp>(loc, adaptor.getState());
         auto columnBuilders = rewriter.create<util::UnPackOp>(loc, loaded);
         for (size_t i = 0; i < members.size(); i++) {
            auto attribute = materializeOp.getMapping().getColumnRef(members[i]);
            auto val = mapping.resolve(materializeOp, attribute);
            auto asArrayBuilder = rewriter.create<arrow::BuilderFromPtr>(loc, columnBuilders.getResult(i));
            rewriter.create<db::AppendArrowOp>(loc, asArrayBuilder, val);
         }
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
      auto loc = createOp->getLoc();
      auto members = resultTableType.getMembers().getMembers();

      const bool isGPUPath = isDeviceResultTable(adaptor.getState());

      mlir::Value table = rt::ArrowTable::createEmpty(rewriter, loc)({})[0];

      if (isGPUPath && kGpuRowIndexedResultTable) {
         // adaptor.getState() is the host copy of the GpuResultTable.
         mlir::Value finished = rt::DeviceMemoryFuncs::finishGpuResultTable(rewriter, loc)({adaptor.getState()})[0];
         for (size_t i = 0; i < members.size(); i++) {
            mlir::Value index = rewriter.create<arith::ConstantIntOp>(loc, i, rewriter.getI32Type());
            auto column = rt::DeviceMemoryFuncs::gpuResultTableColumn(rewriter, loc)({finished, index})[0];
            mlir::Value columnName = rewriter.create<util::CreateConstVarLen>(
               loc, util::VarLen32Type::get(getContext()),
               mlir::cast<mlir::StringAttr>(createOp.getColumns()[i]));
            table = rt::ArrowTable::addColumn(rewriter, loc)({table, columnName, column})[0];
         }
      } else if (isGPUPath) {
         // adaptor.getState() is the host copy of the GpuResultBuilders table.
         for (size_t i = 0; i < members.size(); i++) {
            mlir::Value index = rewriter.create<arith::ConstantIntOp>(loc, i, rewriter.getI32Type());
            auto column = rt::DeviceMemoryFuncs::finishGpuResultBuilders(rewriter, loc)({adaptor.getState(), index})[0];
            mlir::Value columnName = rewriter.create<util::CreateConstVarLen>(
               loc, util::VarLen32Type::get(getContext()),
               mlir::cast<mlir::StringAttr>(createOp.getColumns()[i]));
            table = rt::ArrowTable::addColumn(rewriter, loc)({table, columnName, column})[0];
         }
      } else {
         // CPU path: unchanged.
         mlir::Value loaded = rewriter.create<util::LoadOp>(loc, adaptor.getState());
         auto columnBuilders = rewriter.create<util::UnPackOp>(loc, loaded);
         for (size_t i = 0; i < columnBuilders.getNumResults(); i++) {
            auto column = rt::ArrowColumnBuilder::finish(rewriter, loc)(
               {columnBuilders.getResult(i)})[0];
            mlir::Value columnName = rewriter.create<util::CreateConstVarLen>(
               loc, util::VarLen32Type::get(getContext()),
               mlir::cast<mlir::StringAttr>(createOp.getColumns()[i]));
            table = rt::ArrowTable::addColumn(rewriter, loc)({table, columnName, column})[0];
         }
      }
      rewriter.replaceOp(createOp, table);
      return success();
   }
};

namespace {
[[maybe_unused]] bool isResultTableBuiltOnGPU(subop::GenericCreateOp createOp) {
   auto containingStep = createOp->getParentOfType<subop::ExecutionStepOp>();
   if (!containingStep) return false;
   auto returnOp = mlir::cast<subop::ExecutionStepReturnOp>(
      containingStep.getSubOps().front().getTerminator());
   for (auto [retVal, stepResult] : llvm::zip(returnOp->getOperands(), containingStep->getResults())) {
      if (retVal != createOp.getResult()) continue;
      for (auto* user : stepResult.getUsers()) {
         if (auto userStep = mlir::dyn_cast<subop::ExecutionStepOp>(user))
            if (userStep.isOnGPU()) return true;
      }
   }
   return false;
}
} // namespace

namespace {
int32_t physicalByteWidth(mlir::Type type) {
   auto baseType = getBaseType(type);
   if (baseType.isIndex()) return 8;
   if (isIntegerType(baseType, 1)) return 0; // bool — bit-packed, special case
   if (auto w = getIntegerWidth(baseType, false)) return w / 8;
   if (auto w = getIntegerWidth(baseType, true)) return w / 8;
   if (auto f = mlir::dyn_cast_or_null<mlir::FloatType>(baseType)) return f.getWidth() / 8;
   if (mlir::isa<db::DecimalType>(baseType)) return 16; // decimal128
   if (auto d = mlir::dyn_cast_or_null<db::DateType>(baseType))
      return d.getUnit() == db::DateUnitAttr::day ? 4 : 8;
   if (mlir::isa<db::TimestampType>(baseType)) return 8;
   if (mlir::isa<db::StringType>(baseType)) return 0; // variable-length
   if (auto c = mlir::dyn_cast_or_null<db::CharType>(baseType))
      return c.getLen() <= 1 ? 4 : 0; // matches arrowDescrFromType
   assert(false && "unknown type for physicalByteWidth");
   return 0;
}
} // namespace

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
      auto loc = createOp->getLoc();
      auto members = tableType.getMembers().getMembers();
      std::string descr;
      const bool usedForGPU = isMovedToDevice(createOp);

      if (usedForGPU && kGpuRowIndexedResultTable) {
         auto numCols = members.size();
         mlir::Value table;
         rewriter.atStartOf(&createOp->getParentOfType<mlir::func::FuncOp>().getBody().front(), [&](SubOpRewriter& rewriter) {
            auto tableSize = rewriter.create<arith::ConstantIndexOp>(loc, gpuResultTableSize(numCols));
            table = rewriter.create<util::AllocOp>(loc, rewriter.getI8PtrType(), tableSize);
         });
         auto numColsI32 = rewriter.create<arith::ConstantIntOp>(loc, numCols, rewriter.getI32Type());
         rt::DeviceMemoryFuncs::initGpuResultTableOnCPU(rewriter, loc)({table, numColsI32});
         for (size_t i = 0; i < numCols; i++) {
            auto type = memberManager.getType(members[i]);
            auto baseType = getBaseType(type);
            const int32_t bw = isIntegerType(baseType, 1) ? -1 : physicalByteWidth(type);
            mlir::Value typeDescr = rewriter.create<util::CreateConstVarLen>(loc, util::VarLen32Type::get(getContext()), arrowDescrFromType(baseType));
            auto column = rewriter.create<arith::ConstantIntOp>(loc, i, rewriter.getI32Type());
            auto byteWidth = rewriter.create<arith::ConstantIntOp>(loc, bw, rewriter.getI32Type());
            rt::DeviceMemoryFuncs::initGpuResultColumnOnCPU(rewriter, loc)({table, column, byteWidth, typeDescr});
         }
         rewriter.replaceOp(createOp, table); // state is ref<i8>, not ref<tuple<...>>
         return mlir::success();
      } else if (usedForGPU) {
         // A GpuResultBuilders header, then one template builder per column; the per-simdgroup
         // builders are made from the templates on the device.
         auto numCols = members.size();
         mlir::Value array;
         rewriter.atStartOf(&createOp->getParentOfType<mlir::func::FuncOp>().getBody().front(), [&](SubOpRewriter& rewriter) {
            auto arraySize = rewriter.create<arith::ConstantIndexOp>(loc, gpuResultBuildersHeaderSize + numCols * gpuColumnBuilderSize);
            array = rewriter.create<util::AllocOp>(loc, rewriter.getI8PtrType(), arraySize);
         });
         for (size_t i = 0; i < numCols; i++) {
            auto type = memberManager.getType(members[i]);
            auto baseType = getBaseType(type);
            const int32_t bw = isIntegerType(baseType, 1) ? -1 : physicalByteWidth(type);
            mlir::Value typeDescr = rewriter.create<util::CreateConstVarLen>(loc, util::VarLen32Type::get(getContext()), arrowDescrFromType(baseType));
            auto byteWidth = rewriter.create<arith::ConstantIntOp>(loc, bw, rewriter.getI32Type());
            auto offset = rewriter.create<arith::ConstantIndexOp>(loc, gpuResultBuildersHeaderSize + i * gpuColumnBuilderSize);
            mlir::Value builderPtr = rewriter.create<util::ArrayElementPtrOp>(loc, rewriter.getI8PtrType(), array, offset);
            rt::DeviceMemoryFuncs::initGpuColumnBuilderOnCPU(rewriter, loc)({builderPtr, byteWidth, typeDescr});
         }
         auto numColsI32 = rewriter.create<arith::ConstantIntOp>(loc, numCols, rewriter.getI32Type());
         rt::DeviceMemoryFuncs::createGpuResultBuilders(rewriter, loc)({array, numColsI32});
         rewriter.replaceOp(createOp, array); // state is ref<i8>, not ref<tuple<...>>
         return mlir::success();
      } else {
         llvm::SmallVector<mlir::Value> columnBuilders;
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

void populateResultTablePatternsCPU(PatternRegistrar& patterns) {
   patterns.add<SetResultOpLowering>();
   patterns.add<CreateTableLowering>();
   patterns.add<MaterializeTableLowering>();
   patterns.add<CreateFromResultTableLowering>();
   patterns.add<MergeThreadLocalResultTable>();
}
void populateResultTablePatternsGPU(PatternRegistrar& patterns) {
   patterns.add<CreateTableLowering>();
   patterns.add<MaterializeTableLowering>();
   patterns.add<CreateFromResultTableLowering>();
   patterns.add<MergeThreadLocalResultTable>();
}

} // namespace lingodb::compiler::subop_to_cf
