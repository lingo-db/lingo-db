// Base tables: scanning (CPU and the GPU scan kernel), gathering columns, external tables.
#include "../DeviceFunctions.h"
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
      // The GPU scan passes the column array pointer instead of the arrays (fewer registers).
      bool arraysByPointer = mlir::isa<util::RefType>(unpacked[1].getType());
      llvm::SmallVector<mlir::Value> unPackedColumns;
      if (!arraysByPointer) {
         rewriter.createOrFold<util::UnPackOp>(unPackedColumns, gatherOp->getLoc(), unpacked[1]);
      }
      for (size_t i = 0; i < columns.getMembers().size(); i++) {
         auto c = columns.getMembers()[i];
         if (gatherOp.getMapping().hasMember(c)) {
            auto columnDefAttr = gatherOp.getMapping().getColumnDef(c);
            mlir::Value colArray;
            if (arraysByPointer) {
               auto ci = rewriter.create<mlir::arith::ConstantIndexOp>(gatherOp->getLoc(), i);
               colArray = rewriter.create<util::LoadOp>(gatherOp->getLoc(), unpacked[1], ci);
            } else {
               colArray = unPackedColumns[i];
            }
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
      mlir::Value dataSource = rt::DataSource::get(rewriter, op->getLoc())({description})[0];
      rewriter.getQueryState().tableDescriptions[dataSource] = op.getDescr().str();
      rewriter.replaceOp(op, dataSource);
      return mlir::success();
   }
};

namespace {
[[maybe_unused]] std::pair<mlir::Value, mlir::Value> getGPUBatchStartStep(SubOpRewriter& rewriter, mlir::Location loc, bool batchToGPU = false) {
   mlir::Value batchLoopStart, batchLoopStep;
   if (batchToGPU) { // each batch is processed by all threads
      batchLoopStart = rewriter.create<mlir::arith::ConstantIntOp>(loc, 0, 32);
      batchLoopStep = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 32);
   } else { // batches are processed by blocks, so if we SOMEHOW (shouldn't normally happen) got a kernel config with gridDimX < numBatches, do a safe option of a block visiting >1 batches.
      batchLoopStart = rewriter.create<mlir::gpu::BlockIdOp>(loc, mlir::gpu::Dimension::x);
      batchLoopStart = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), batchLoopStart);
      batchLoopStep = rewriter.create<mlir::gpu::GridDimOp>(loc, mlir::gpu::Dimension::x);
      batchLoopStep = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), batchLoopStep);
   }
   return {batchLoopStart, batchLoopStep};
}
} // namespace

class ScanRefsTableLoweringGPU : public SubOpConversionPattern<subop::ScanRefsOp> {
   public:
   using SubOpConversionPattern<subop::ScanRefsOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanRefsOp scanOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto& memberManager = getContext()->getLoadedDialect<subop::SubOperatorDialect>()->getMemberManager();
      if (!mlir::isa<subop::TableType>(scanOp.getState().getType())) return failure();
      auto loc = scanOp->getLoc();
      auto* ctxt = scanOp->getContext();
      subop::TableEntryRefType refType = mlir::cast<subop::TableEntryRefType>(scanOp.getRef().getColumn().type);
      std::string memberMapping = "[";
      std::vector<mlir::Type> accessedColumnTypes;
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
      mlir::Block* gpuKernelBody = rewriter.getGPUKernelBody();
      if (auto descr = rewriter.getQueryState().tableDescriptions.find(adaptor.getState()); descr != rewriter.getQueryState().tableDescriptions.end()) {
         rewriter.getQueryState().gpuTableScans.emplace_back(descr->second, memberMapping);
      }

      mlir::func::FuncOp getRoundedBatchLengthFunc;
      mlir::func::FuncOp getWarpBufferPtrFunc;

      mlir::func::FuncOp getWarpBufferSizeFunc;
      mlir::func::FuncOp getSMemPtr;

      auto i32 = rewriter.getI32Type();
      {
         getSMemPtr = deviceFns(rewriter).getSmemPtr();
         getRoundedBatchLengthFunc = deviceFns(rewriter).getRoundedBatchLength();
         getWarpBufferPtrFunc = deviceFns(rewriter).getWarpBufferPtr();
         getWarpBufferSizeFunc = deviceFns(rewriter).getWarpBufferSize();
      }
      llvm::SmallVector<BufferingInfo> collectedBufferings;

      // The per-warp buffers of the step's bufferings are carved from the block's slice at the kernel entry.
      rewriter.atStartOf(gpuKernelBody, [&](SubOpRewriter& rewriter) {
         mlir::Value dynamicSharedMemoryBase = rewriter.create<mlir::func::CallOp>(loc, getSMemPtr, mlir::ValueRange{}).getResult(0);

         scanOp->getParentOfType<subop::ExecutionStepOp>().walk([&](subop::BufferingOp buffering) {
            llvm::SmallVector<mlir::Type> types;
            for (auto c : buffering.getColumns()) {
               auto t = mlir::cast<tuples::ColumnRefAttr>(c).getColumn().type;

               auto converted = typeConverter->convertType(t);
               if (converted.getDialect().getNamespace() == "subop") {
                  assert(false);
               }
               if (mlir::isa<subop::TableEntryRefType>(t)) {
                  converted = rewriter.getI32Type();
               }
               types.push_back(converted);
            }
            auto tplType = mlir::TupleType::get(ctxt, types);
            mlir::Value size = rewriter.create<util::SizeOfOp>(loc, mlir::IndexType::get(ctxt), tplType);
            mlir::Value i32Size = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), size);

            mlir::Value warpBufferSize = rewriter.create<mlir::func::CallOp>(loc, getWarpBufferSizeFunc, mlir::ValueRange{i32Size}).getResult(0);
            mlir::Value idxWarpBufferSize = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), warpBufferSize);
            mlir::Value bufferNum = rewriter.create<arith::ConstantIntOp>(loc, collectedBufferings.size(), 32);
            mlir::Value offsetPtr = rewriter.create<util::AllocaOp>(loc, util::RefType::get(i32), mlir::Value());
            mlir::Value hasMaterializedPtr = rewriter.create<util::AllocaOp>(loc, util::RefType::get(rewriter.getI1Type()), mlir::Value());
            mlir::Value bufferPtr = rewriter.create<mlir::func::CallOp>(loc, getWarpBufferPtrFunc, mlir::ValueRange{dynamicSharedMemoryBase, i32Size}).getResult(0);
            bufferPtr = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(tplType), bufferPtr);
            dynamicSharedMemoryBase = rewriter.create<util::ArrayElementPtrOp>(loc, dynamicSharedMemoryBase.getType(), dynamicSharedMemoryBase, idxWarpBufferSize);

            collectedBufferings.push_back({buffering, tplType, bufferNum, offsetPtr, hasMaterializedPtr, bufferPtr, mlir::Value{}}); // limit: set per batch below
         });
      });

      mlir::Value memberMappingValue = rewriter.create<util::CreateConstVarLen>(loc, util::VarLen32Type::get(ctxt), memberMapping);
      mlir::Value dataSourceIterator = rt::DataSourceIteration::init(rewriter, loc)({adaptor.getState(), memberMappingValue})[0];
      ColumnMapping mapping;
      auto i16T = mlir::IntegerType::get(ctxt, 16);
      mlir::Type recordBatchType = mlir::TupleType::get(ctxt, {rewriter.getI32Type(), rewriter.getI32Type(), util::RefType::get(i16T), util::RefType::get(arrow::ArrayType::get(ctxt))});

      // create device function in gpu module for iteration:

      // [Kernel]
      // The scan is lowered directly into the step's kernel body, so that the kernel-local states the
      // step context resolves to (loadGPUStepContext) are in scope for the whole tuple stream.
      // The kernel's own arguments are (batches, numBatches, context).
      mlir::Value scanFuncBodyArgBatchLLVMPtr = gpuKernelBody->addArgument(rewriter.getLLVMPtrType(), loc);
      mlir::Value numBatches = gpuKernelBody->addArgument(rewriter.getI32Type(), loc);
      rewriter.inGPUKernelBody([&](SubOpRewriter& rewriter) {
         //TODO: allocate buffer with/in shared memory
         mlir::Value scanFuncBodyArgContextPtr = rewriter.loadGPUStepContext(loc, typeConverter);

         // Pull the per-launch batch counter out of the GPU context tuple's extras slot (stored by
         // the host below via storeStepRequirementsGPU). Live for the lifetime of the
         // kernel, dominates the scf.while where StealBatch is called.
         size_t batchCounterExtraIdx = rewriter.getNumStepParams();
         auto extTupleType = rewriter.getStepParamsTupleTypeWithExtras({rewriter.getI8PtrType()});
         auto extCtxRef = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(rewriter.getContext(), extTupleType), scanFuncBodyArgContextPtr);
         mlir::Value batchCounter = rewriter.create<util::LoadElementOp>(loc, rewriter.getI8PtrType(), extCtxRef, batchCounterExtraIdx);

         mlir::Value batchI8Ptr = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, rewriter.getI8PtrType(), scanFuncBodyArgBatchLLVMPtr).getResult(0);

         auto [startIdx, step] = getGPUScanStartStep(rewriter, loc);
         // Each block steals batches until none is left; its threads stride over the batch's rows.
         buildStealBatchLoop(rewriter, loc, batchCounter, numBatches, [&](SubOpRewriter& rewriter, mlir::Value afterVal) {
            mlir::Value batchPtr = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(recordBatchType), batchI8Ptr);
            mlir::Value batchLoopIdx = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), afterVal);
            mlir::Value recordBatchPointer = rewriter.create<util::ArrayElementPtrOp>(loc, batchPtr.getType(), batchPtr, batchLoopIdx);
            mlir::Value ptrToColumns = rewriter.create<util::LoadElementOp>(loc, util::RefType::get(arrow::ArrayType::get(ctxt)), recordBatchPointer, 3);
            auto length = rewriter.create<util::LoadElementOp>(loc, rewriter.getI32Type(), recordBatchPointer, 0);
            mlir::Value roundedLength = rewriter.create<mlir::func::CallOp>(loc, getRoundedBatchLengthFunc, mlir::ValueRange{length}).getResult(0);
            mlir::Value numBuffers = rewriter.create<arith::ConstantIntOp>(loc, collectedBufferings.size(), 32);
            mlir::Value roundedLengthWithExtraSteps = rewriter.create<arith::AddIOp>(loc, roundedLength, rewriter.create<arith::MulIOp>(loc, step, numBuffers));
            auto globalOffset = rewriter.create<util::LoadElementOp>(loc, rewriter.getI32Type(), recordBatchPointer, 1);
            auto c0I32 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 0, 32);

            for (size_t currBuffering = 0; currBuffering < collectedBufferings.size(); currBuffering++) {
               auto& bufferInfo = collectedBufferings[currBuffering];
               rewriter.create<util::StoreOp>(loc, c0I32, bufferInfo.offsetRegPtr, mlir::Value{});
               rewriter.create<mlir::func::CallOp>(loc, deviceFns(rewriter).warpBufferOffsetStore(), mlir::ValueRange{bufferInfo.bufferNum, c0I32});
               mlir::Value numBuffers = rewriter.create<arith::ConstantIntOp>(loc, currBuffering, 32);
               bufferInfo.limit = rewriter.create<arith::AddIOp>(loc, roundedLength, rewriter.create<arith::MulIOp>(loc, step, numBuffers));
            }
            auto forOp2 = rewriter.create<mlir::scf::ForOp>(loc, startIdx, roundedLengthWithExtraSteps, step, mlir::ValueRange{});
            rewriter.atStartOf(forOp2.getBody(), [&](SubOpRewriter& rewriter) {
               auto c0I1 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 0, 1);
               for (size_t currBuffering = 0; currBuffering < collectedBufferings.size(); currBuffering++) {
                  auto& bufferInfo = collectedBufferings[currBuffering];
                  rewriter.create<util::StoreOp>(loc, c0I1, bufferInfo.hasMaterializedPtr, mlir::Value{});
               }
               // store 0 into hasMaterializedPtr
               mlir::Value normalIteration = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, forOp2.getInductionVar(), length);
               rewriter.scanKernel.baseBlock = normalIteration.getParentBlock();
               rewriter.scanKernel.rowIdx = forOp2.getInductionVar();
               rewriter.scanKernel.bufferingInfos = collectedBufferings;
               rewriter.create<mlir::scf::IfOp>(loc, normalIteration, [&](mlir::OpBuilder& builder1, mlir::Location loc) {
                  mlir::Value withOffset = rewriter.create<mlir::arith::AddIOp>(loc, forOp2.getInductionVar(), globalOffset);
                  withOffset = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), withOffset);
                  auto currentRecord = rewriter.create<util::PackOp>(loc, mlir::ValueRange{withOffset, ptrToColumns});
                  //todo: "store block somewhere globally"
                  mapping.define(scanOp.getRef(), currentRecord);
                  rewriter.replaceTupleStream(scanOp, mapping);
                  rewriter.create<mlir::scf::YieldOp>(loc);
               });
            });
         });
      });

      // [Wrapper] launch as kernel(batches, numBatches, context), with the runtime's geometry
      // (DeviceMemoryManager::getScanLaunchGeometry): an auto-sized grid, clamped to the device caps
      // the kernel-local slot arrays are sized for, and a block that is auto-sized or a limit.
      auto wrapper = rewriter.getGPUStepWrapper();
      // Dynamic shared memory: one u32 fill level per warp buffering (the runtime's warpBufferOffsetPtr).
      const int32_t fillLevelBytes = sizeof(uint32_t) * collectedBufferings.size();
      rewriter.finalizeAndLaunchGPUKernel(loc, fillLevelBytes, [&](SubOpRewriter::GPUStepLaunch& launch) {
         mlir::Value recordBatchesPtr = rewriter.create<mlir::UnrealizedConversionCastOp>(loc, rewriter.getLLVMPtrType(), wrapper.getArgument(0)).getResult(0);
         return std::vector<mlir::Value>{recordBatchesPtr, wrapper.getArgument(1), launch.contextPtr};
      });
      // [Main]
      //    Get context tuple loaded on GPU and call data source iteration.
      // The launch's work-stealing counter (null if the runtime keeps its own, as cudaRT does) goes
      // into the GPU context tuple's extras slot; the kernel reads it back (see above) and passes it
      // to StealBatch.
      mlir::Value batchCounterHost = rt::DeviceMemoryFuncs::getWorkStealingCounter(rewriter, loc)({})[0];
      auto gpuContextPtr = rewriter.storeStepRequirementsGPU({batchCounterHost});
      mlir::Value functionPointer = rewriter.create<mlir::func::ConstantOp>(loc, wrapper.getFunctionType(), SymbolRefAttr::get(rewriter.getStringAttr(wrapper.getSymName())));
      // What the runtime's launch geometry may depend on (DeviceMemoryManager::getScanLaunchGeometry):
      // whether the kernel probes a lookup-side hash table per row (the scan's execution step takes
      // one as operand), and the bytes of tuples one warp buffers (each buffering keeps 2*32 tuples
      // per warp in the per-block warp-buffer slice, see getWarpBufferSize).
      bool probes = false;
      if (auto step = scanOp->getParentOfType<subop::ExecutionStepOp>()) {
         for (mlir::Value operand : step->getOperands()) {
            if (mlir::isa<subop::OAMultiMapType, subop::HashIndexedViewType>(operand.getType())) {
               probes = true;
               break;
            }
         }
      }
      mlir::Value probesConst = rewriter.create<arith::ConstantIntOp>(loc, probes, 1);
      mlir::Value warpBufferBytes = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      for (auto& bufferInfo : collectedBufferings) {
         mlir::Value bytes = rewriter.create<arith::MulIOp>(loc, rewriter.create<util::SizeOfOp>(loc, rewriter.getIndexType(), bufferInfo.itemType), rewriter.create<arith::ConstantIndexOp>(loc, 2 * kGpuWarpSize));
         warpBufferBytes = rewriter.create<arith::AddIOp>(loc, warpBufferBytes, bytes);
      }
      warpBufferBytes = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), warpBufferBytes);
      // Runtime will use context tuple for the wrapper callback, additionally supplying wrapper with batch, kernel launch params and stream.
      rt::DataSourceIteration::iterateGPU(rewriter, loc)({dataSourceIterator, functionPointer, gpuContextPtr, probesConst, warpBufferBytes});
      return success();
   }
};

void populateTablePatternsCPU(PatternRegistrar& patterns) {
   patterns.add<GetExternalTableLowering>();
   patterns.add<ScanRefsTableLowering>();
   patterns.add<TableRefGatherOpLowering>();
}
void populateTablePatternsGPU(PatternRegistrar& patterns) {
   patterns.add<GetExternalTableLowering>();
   patterns.add<ScanRefsTableLoweringGPU>();
   patterns.add<TableRefGatherOpLowering>();
}

} // namespace lingodb::compiler::subop_to_cf
