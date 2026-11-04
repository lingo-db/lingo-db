#include "lingodb/compiler/Conversion/SubOpToControlFlow/SubOpToControlFlowPass.h"

#include "Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {
bool EntryStorageHelper::compressionEnabled = true;
bool EntryStorageHelper::gpuEntryLocks = false;
} // namespace lingodb::compiler::subop_to_cf

using namespace lingodb::compiler::subop_to_cf;
namespace {
struct SubOpToControlFlowLoweringPass
   : public mlir::PassWrapper<SubOpToControlFlowLoweringPass, OperationPass<mlir::ModuleOp>> {
   MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SubOpToControlFlowLoweringPass)
   virtual llvm::StringRef getArgument() const override { return "lower-subop-to-cf"; }

   SubOpToControlFlowLoweringPass() {}
   void getDependentDialects(DialectRegistry& registry) const override {
      registry.insert<LLVM::LLVMDialect, db::DBDialect, scf::SCFDialect, mlir::cf::ControlFlowDialect, util::UtilDialect, memref::MemRefDialect, arith::ArithDialect, arrow::ArrowDialect, subop::SubOperatorDialect, mlir::gpu::GPUDialect>();
   }
   void runOnOperation() final;
};

}; // namespace

#if !(GPU_ENABLED == 1 && CUDA_GPU_ENABLED != 1)
// cudaRT lowers everything with the generic GPU patterns.
void lingodb::compiler::subop_to_cf::populateBackendPatternsGPU(PatternRegistrar& patterns) {}
#endif
namespace {
PatternList getGPUPatternList(TypeConverter& typeConverter, mlir::MLIRContext* ctxt) {
   PatternList patterns;
   PatternRegistrar registrar(patterns, typeConverter, ctxt);
   populateBackendPatternsGPU(registrar);
   populateResultTablePatternsGPU(registrar);
   populateSimpleStatePatternsGPU(registrar);
   populateKernelLocalPatternsGPU(registrar);
   populateTablePatternsGPU(registrar);
   populateBufferPatternsGPU(registrar);
   populateOAMultiMapPatternsGPU(registrar);
   populateHashMapPatternsGPU(registrar);
   populateHashMultiMapPatternsGPU(registrar);
   populateExternalHashIndexPatternsGPU(registrar);
   populateSortedViewPatternsGPU(registrar);
   populateViewsPatternsGPU(registrar);
   populateContinuousViewPatternsGPU(registrar);
   populateHeapPatternsGPU(registrar);
   populatePreAggregationPatternsGPU(registrar);
   populateReducePatternsGPU(registrar);
   populateBufferingPatternsGPU(registrar);
   populateTupleStreamPatternsGPU(registrar);
   return patterns;
}
// The wrapper of a GPU step: the callback (batch*, numBatches, context*, gridDim.x, blockDim.x,
// stream) through which the host launches the step's kernel, directly or per batch from the runtime
// (DataSourceIteration::iterateGPU). It starts as a bare return; the pattern that builds the kernel
// inserts the launch before it (SubOpRewriter::atGPUStepLaunch).
mlir::func::FuncOp createGPUStepWrapper(SubOpRewriter& rewriter, ModuleOp parentModule, int stepId) {
   auto loc = parentModule.getLoc();
   llvm::SmallVector<mlir::Type> argTypes{rewriter.getI8PtrType(), rewriter.getI32Type(), rewriter.getI8PtrType(), rewriter.getI32Type(), rewriter.getI32Type(), rewriter.getI8PtrType()};
   mlir::func::FuncOp stepWrapper;
   rewriter.atStartOf(parentModule.getBody(), [&](SubOpRewriter& rewriter) {
      stepWrapper = rewriter.create<mlir::func::FuncOp>(loc, "gpu_step_" + std::to_string(stepId), mlir::FunctionType::get(rewriter.getContext(), argTypes, TypeRange()));
      auto* stepWrapperBody = new Block;
      for (mlir::Type argType : argTypes) stepWrapperBody->addArgument(argType, loc);
      rewriter.atStartOf(stepWrapperBody, [&](SubOpRewriter& rewriter) {
         rewriter.create<mlir::func::ReturnOp>(loc);
      });
      stepWrapper.getBody().push_back(stepWrapperBody);
   });
   return stepWrapper;
}

// A GPU step is lowered into three places: host code at the step's position (state moves, the call
// of the wrapper), the step wrapper, and the step's kernel in a gpu.module of its own. The kernel
// body is a detached block that the patterns fill; the one that drives the step (its scan, sort or
// merge) finalizes it into a gpu.func (SubOpRewriter::finalizeGPUKernel) and emits the launch.
void handleExecutionStepGPU(PatternList& patterns, QueryLoweringState& queryState, subop::ExecutionStepOp step, subop::ExecutionGroupOp executionGroup, mlir::IRMapping& mapping, mlir::TypeConverter& typeConverter) {
   static int stepCounter{0};
   auto* ctxt = step->getContext();
   ModuleOp parentModule = step->getParentOfType<ModuleOp>();
   if (!parentModule->hasAttr(mlir::gpu::GPUDialect::getContainerModuleAttrName())) {
      parentModule->setAttr(mlir::gpu::GPUDialect::getContainerModuleAttrName(), UnitAttr::get(ctxt));
   }
   SubOpRewriter rewriter(patterns, queryState, step, mapping);
   mlir::func::FuncOp stepWrapper = createGPUStepWrapper(rewriter, parentModule, stepCounter++);

   // One FRESH gpu.module per execution step.
   //
   // Never reuse another step's module. Fixed-name device helpers (GrowingBufferInsertWarp,
   // PreAggregationHTFragInsert*, ...) are declared get-or-create *per module*, and kernels
   // reference them by symbol, so a module must be self-contained: every symbol a step's
   // kernels reference is declared in that same step's module. Both historical failure modes
   // come from mixing steps -- reusing a module and re-`create`ing a fixed name gives
   // 'redefinition of symbol', while opening a second module mid-query leaves kernels
   // pointing at the previous module's symbols ('does not reference a valid function').
   //
   // Keeping one module per step also preserves the backend's parallelism: GpuPrecompilePtxPass
   // and GpuModuleToBinaryParallelPass both `llvm::parallelFor` over the gpu.modules, so
   // collapsing a query to a single module serializes serialization+JIT (~5.5x wall-clock on
   // TPC-H SF10, even though it is slightly less total work).
   mlir::gpu::GPUModuleOp gpuModule;
   rewriter.atStartOf(parentModule.getBody(), [&](SubOpRewriter& rewriter) {
      gpuModule = rewriter.create<mlir::gpu::GPUModuleOp>(parentModule.getLoc(), "GPU_MODULE_" + std::to_string(stepCounter));
   });
   rewriter.setGPUModule(gpuModule);

   mlir::Block* kernelBody = new mlir::Block;
   rewriter.atStartOf(kernelBody, [&](SubOpRewriter& rewriter) {
      rewriter.create<mlir::gpu::ReturnOp>(gpuModule.getLoc());
   });
   rewriter.setGPUKernelBody(kernelBody);

   rewriter.setGPUStepWrapper(stepWrapper);

   for (auto [param, arg, isThreadLocal] : llvm::zip(step.getInputs(), step.getSubOps().front().getArguments(), step.getIsThreadLocal())) {
      mlir::Value input = mapping.lookup(param);
      if (!mlir::cast<mlir::BoolAttr>(isThreadLocal).getValue() || mlir::isa<subop::KernelLocalType>(param.getType())) {
         // Non-local, or a GPU kernel-local handle: the array pointer flows into the kernel via the
         // context tuple; the per-worker slot is resolved device-side in loadStepRequirements.
         rewriter.map(arg, input);
      } else {
         mlir::OpBuilder b(executionGroup);
         mlir::Value threadLocal = rt::ThreadLocal::getLocal(b, b.getUnknownLoc())({mapping.lookup(param)})[0];
         threadLocal = b.create<util::GenericMemrefCastOp>(threadLocal.getLoc(), typeConverter.convertType(arg.getType()), threadLocal);
         rewriter.map(arg, threadLocal);
      }
   }
   std::vector<mlir::Operation*> ops;
   for (auto& op : step.getSubOps().front()) {
      if (&op == step.getSubOps().front().getTerminator()) {
         break;
      }
      ops.push_back(&op);
   }
   for (auto* op : ops) {
      rewriter.rewrite(op, executionGroup);
   }
   auto returnOp = mlir::cast<subop::ExecutionStepReturnOp>(step.getSubOps().front().getTerminator());
   for (auto [i, o] : llvm::zip(returnOp.getInputs(), step.getResults())) {
      mapping.map(o, rewriter.getMapped(i));
   }
   rewriter.cleanup();
}

PatternList getCPUPatternList(TypeConverter& typeConverter, mlir::MLIRContext* ctxt) {
   PatternList patterns;
   PatternRegistrar registrar(patterns, typeConverter, ctxt);
   populateResultTablePatternsCPU(registrar);
   populateSimpleStatePatternsCPU(registrar);
   populateStateContextSwitchPatternsCPU(registrar);
   populateKernelLocalPatternsCPU(registrar);
   populateTablePatternsCPU(registrar);
   populateBufferPatternsCPU(registrar);
   populateOAMultiMapPatternsCPU(registrar);
   populateHashMapPatternsCPU(registrar);
   populateHashMultiMapPatternsCPU(registrar);
   populateExternalHashIndexPatternsCPU(registrar);
   populateSortedViewPatternsCPU(registrar);
   populateViewsPatternsCPU(registrar);
   populateContinuousViewPatternsCPU(registrar);
   populateHeapPatternsCPU(registrar);
   populatePreAggregationPatternsCPU(registrar);
   populateReducePatternsCPU(registrar);
   populateBufferingPatternsCPU(registrar);
   populateTupleStreamPatternsCPU(registrar);
   return patterns;
}
void handleExecutionStepCPU(PatternList& patternList, QueryLoweringState& queryState, subop::ExecutionStepOp step, subop::ExecutionGroupOp executionGroup, mlir::IRMapping& mapping, mlir::TypeConverter& typeConverter) {
   SubOpRewriter rewriter(patternList, queryState, step, mapping);

   for (auto [param, arg, isThreadLocal] : llvm::zip(step.getInputs(), step.getSubOps().front().getArguments(), step.getIsThreadLocal())) {
      mlir::Value input = mapping.lookup(param);
      if (!mlir::cast<mlir::BoolAttr>(isThreadLocal).getValue()) {
         rewriter.map(arg, input);
      } else {
         mlir::OpBuilder b(executionGroup);
         mlir::Value threadLocal = rt::ThreadLocal::getLocal(b, b.getUnknownLoc())({mapping.lookup(param)})[0];
         threadLocal = b.create<util::GenericMemrefCastOp>(threadLocal.getLoc(), typeConverter.convertType(arg.getType()), threadLocal);
         rewriter.map(arg, threadLocal);
      }
   }
   llvm::SmallVector<mlir::Operation*> ops;
   for (auto& op : step.getSubOps().front()) {
      if (&op == step.getSubOps().front().getTerminator()) {
         break;
      }
      ops.push_back(&op);
   }
   for (auto* op : ops) {
      rewriter.rewrite(op, executionGroup);
   }
   auto returnOp = mlir::cast<subop::ExecutionStepReturnOp>(step.getSubOps().front().getTerminator());
   for (auto [i, o] : llvm::zip(returnOp.getInputs(), step.getResults())) {
      mapping.map(o, rewriter.getMapped(i));
   }
   rewriter.cleanup();
}
} // namespace

void SubOpToControlFlowLoweringPass::runOnOperation() {
   auto module = getOperation();
   getContext().getLoadedDialect<util::UtilDialect>()->getFunctionHelper().setParentModule(module);
   auto* ctxt = &getContext();

   TypeConverter typeConverter;
   typeConverter.addConversion([](mlir::Type t) { return t; });
   typeConverter.addConversion([&](mlir::TupleType tupleType) {
      return convertTuple(tupleType, typeConverter);
   });
   typeConverter.addConversion([&](subop::TableType t) -> Type {
      return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
   });
   typeConverter.addConversion([&](subop::LocalTableType t) -> Type {
      return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
   });
   typeConverter.addConversion([&](subop::ResultTableType t) -> Type {
      llvm::SmallVector<mlir::Type> types;
      for (size_t i = 0; i < t.getMembers().getMembers().size(); i++) {
         types.push_back(util::RefType::get(mlir::IntegerType::get(t.getContext(), 8)));
      }
      return util::RefType::get(mlir::TupleType::get(ctxt, types));
   });
   typeConverter.addConversion([&](subop::BufferType t) -> Type {
      return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
   });
   typeConverter.addConversion([&](subop::SortedViewType t) -> Type {
      return util::BufferType::get(t.getContext(), EntryStorageHelper(nullptr, t.getBasedOn().getMembers(), t.hasLock(), &typeConverter).getStorageType());
   });
   typeConverter.addConversion([&](subop::ArrayType t) -> Type {
      return util::BufferType::get(t.getContext(), EntryStorageHelper(nullptr, t.getMembers(), t.hasLock(), &typeConverter).getStorageType());
   });
   typeConverter.addConversion([&](subop::ContinuousViewType t) -> Type {
      return util::BufferType::get(t.getContext(), EntryStorageHelper(nullptr, t.getBasedOn().getMembers(), t.hasLock(), &typeConverter).getStorageType());
   });
   typeConverter.addConversion([&](subop::SimpleStateType t) -> Type {
      return util::RefType::get(t.getContext(), EntryStorageHelper(nullptr, t.getMembers(), t.hasLock(), &typeConverter).getStorageType());
   });
   typeConverter.addConversion([&](subop::HashMapType t) -> Type {
      return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
   });
   typeConverter.addConversion([&](subop::PreAggrHtFragmentType t) -> Type {
      return util::RefType::get(t.getContext(), util::RefType::get(t.getContext(), getHtEntryType(t, typeConverter)));
   });
   typeConverter.addConversion([&](subop::PreAggrHtType t) -> Type {
      return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
   });
   typeConverter.addConversion([&](subop::HashMultiMapType t) -> Type {
      return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
   });
   typeConverter.addConversion([&](subop::ThreadLocalType t) -> Type {
      return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
   });
   typeConverter.addConversion([&](subop::KernelLocalType t) -> Type {
      // The persistent kernel-local handle lowers to the i8* device array of per-worker slots.
      return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
   });
   typeConverter.addConversion([&](subop::SegmentTreeViewType t) -> Type {
      return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
   });
   typeConverter.addConversion([&](subop::HashIndexedViewType t) -> Type {
      return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
   });
   typeConverter.addConversion([&](subop::OAMultiMapType t) -> Type {
      return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
   });
   typeConverter.addConversion([&](subop::HeapType t) -> Type {
      return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
   });
   typeConverter.addConversion([&](subop::ExternalHashIndexType t) -> Type {
      return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
   });
   typeConverter.addConversion([&](subop::ListType t) -> Type {
      if (auto lookupEntryRefType = mlir::dyn_cast_or_null<subop::LookupEntryRefType>(t.getT())) {
         if (mlir::isa<subop::HashMapType>(lookupEntryRefType.getState())) {
            return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
         }
         if (auto hashMultiMapType = mlir::dyn_cast_or_null<subop::HashMultiMapType>(lookupEntryRefType.getState())) {
            return util::RefType::get(t.getContext(), getHashMultiMapEntryType(hashMultiMapType, typeConverter));
         }
         if (auto externalHashIndexRefType = mlir::dyn_cast_or_null<subop::ExternalHashIndexType>(t.getT())) {
            return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
         }
         return mlir::TupleType::get(t.getContext(), {util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8)), mlir::IndexType::get(t.getContext())});
      }
      if (auto hashMapEntryRefType = mlir::dyn_cast_or_null<subop::HashMapEntryRefType>(t.getT())) {
         return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
      }
      if (auto hashMapEntryRefType = mlir::dyn_cast_or_null<subop::PreAggrHTEntryRefType>(t.getT())) {
         return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
      }
      if (auto hashMultiMapEntryRefType = mlir::dyn_cast_or_null<subop::HashMultiMapEntryRefType>(t.getT())) {
         return util::RefType::get(t.getContext(), getHashMultiMapEntryType(hashMultiMapEntryRefType.getHashMultimap(), typeConverter));
      }
      if (auto externalHashIndexRefType = mlir::dyn_cast_or_null<subop::ExternalHashIndexEntryRefType>(t.getT())) {
         return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
      }
      return mlir::Type();
   });
   typeConverter.addConversion([&](subop::HashMapEntryRefType t) -> Type {
      auto hashMapType = t.getHashMap();
      return util::RefType::get(t.getContext(), getHtKVType(hashMapType, typeConverter));
   });
   typeConverter.addConversion([&](subop::PreAggrHTEntryRefType t) -> Type {
      auto hashMapType = t.getHashMap();
      return util::RefType::get(t.getContext(), getHtKVType(hashMapType, typeConverter));
   });
   typeConverter.addConversion([&](subop::LookupEntryRefType t) -> Type {
      if (mlir::isa<subop::HashMapType, subop::PreAggrHtFragmentType>(t.getState())) {
         return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
      }
      if (auto hashMultiMapType = mlir::dyn_cast_or_null<subop::HashMultiMapType>(t.getState())) {
         return util::RefType::get(t.getContext(), getHashMultiMapEntryType(hashMultiMapType, typeConverter));
      }
      if (auto hashIndexedViewType = mlir::dyn_cast_or_null<subop::HashIndexedViewType>(t.getState())) {
         if (hashIndexedViewType.getCompareHashForLookup()) {
            return mlir::TupleType::get(t.getContext(), {util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8)), mlir::IndexType::get(t.getContext())});
         } else {
            return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
         }
      }
      if (auto oaType = mlir::dyn_cast_or_null<subop::OAMultiMapType>(t.getState())) {
         return getOAMultiMapSlotStorage(nullptr, oaType, &typeConverter).getRefType();
      }
      return mlir::TupleType::get(t.getContext(), {util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8)), mlir::IndexType::get(t.getContext())});
   });
   typeConverter.addConversion([&](subop::TableEntryRefType t) -> Type {
      llvm::SmallVector<mlir::Type> arrays;
      for (size_t i = 0; i < t.getMembers().getMembers().size(); i++) {
         arrays.push_back(arrow::ArrayType::get(ctxt));
      }
      auto arrayTupleType = mlir::TupleType::get(ctxt, arrays);
      return mlir::TupleType::get(ctxt, {mlir::IndexType::get(ctxt), arrayTupleType});
   });

   //basic tuple stream manipulation

   //rewriter.rewrite(module.getBody());
   auto cpuPatternList = getCPUPatternList(typeConverter, ctxt);
   auto gpuPatternList = getGPUPatternList(typeConverter, ctxt);
   llvm::SmallVector<mlir::Operation*> toRemove;
   llvm::SmallVector<mlir::Attribute> gpuTableScans;
   module->walk([&](subop::ExecutionGroupOp executionGroup) { // walk over "queries"
      mlir::IRMapping mapping;
      QueryLoweringState queryState; // shared by this query's steps, freed at its end
      //todo: handle arguments of executionGroup
      for (auto& op : executionGroup.getRegion().front().getOperations()) {
         if (auto step = mlir::dyn_cast_or_null<subop::ExecutionStepOp>(&op)) {
#ifdef TRACER
            mlir::Value tracingStep;
            {
               std::string stepLocStr = "";

               if (auto lineLoc = op.getLoc()->dyn_cast_or_null<mlir::FileLineColLoc>()) {
                  auto fileName = lineLoc.getFilename().str();
                  auto baseNameStarts = fileName.find_last_of("/");
                  if (baseNameStarts != std::string::npos) {
                     fileName = fileName.substr(baseNameStarts + 1);
                  }
                  auto endingStarts = fileName.find(".");
                  if (endingStarts != std::string::npos) {
                     fileName = fileName.substr(0, endingStarts);
                  };
                  stepLocStr = fileName + std::string(":") + std::to_string(lineLoc.getLine());
               }
               mlir::OpBuilder builder(executionGroup);

               mlir::Value stepLoc = builder.create<util::CreateConstVarLen>(op.getLoc(), util::VarLen32Type::get(ctxt), stepLocStr);
               tracingStep = rt::ExecutionStepTracing::start(builder, op.getLoc())({stepLoc})[0];
            }
#endif
            if (step.isOnGPU()) {
               handleExecutionStepGPU(gpuPatternList, queryState, step, executionGroup, mapping, typeConverter);
            } else {
               handleExecutionStepCPU(cpuPatternList, queryState, step, executionGroup, mapping, typeConverter);
            }
#if TRACER
            {
               mlir::OpBuilder builder(executionGroup);
               rt::ExecutionStepTracing::end(builder, op.getLoc())({tracingStep});
            }
#endif
         }
      }
      auto returnOp = mlir::cast<subop::ExecutionGroupReturnOp>(executionGroup.getRegion().front().getTerminator());
      llvm::SmallVector<mlir::Value> results;
      for (auto i : returnOp.getInputs()) {
         results.push_back(mapping.lookup(i));
      }
      executionGroup.replaceAllUsesWith(results);
      for (auto& [description, members] : queryState.gpuTableScans) {
         mlir::Builder b(ctxt);
         gpuTableScans.push_back(b.getStrArrayAttr({llvm::StringRef(description), llvm::StringRef(members)}));
      }
      toRemove.push_back(executionGroup);
      return mlir::WalkResult::skip();
   });
   for (auto* op : toRemove) {
      op->dropAllReferences();
      op->dropAllDefinedValueUses();
      op->erase();
   }
   if (!gpuTableScans.empty()) {
      module->setAttr(subop::gpuTableScansAttrName, mlir::ArrayAttr::get(ctxt, gpuTableScans));
   }
   llvm::SmallVector<mlir::Operation*> defs;
   for (auto& op : module.getBody()->getOperations()) {
      if (auto funcOp = mlir::dyn_cast_or_null<mlir::func::FuncOp>(&op)) {
         if (funcOp.getBody().empty()) {
            defs.push_back(&op);
         }
      }
   }
   for (auto* op : defs) {
      op->moveBefore(&module.getBody()->getOperations().front());
   }
   module->walk([&](tuples::GetParamVal getParamVal) {
      getParamVal.replaceAllUsesWith(getParamVal.getParam());
   });
}
//} //namespace
std::unique_ptr<mlir::Pass> subop::createLowerSubOpPass() {
   return std::make_unique<SubOpToControlFlowLoweringPass>();
}
void subop::setCompressionEnabled(bool compressionEnabled) {
   EntryStorageHelper::compressionEnabled = compressionEnabled;
}
void subop::setGPUEntryLocks(bool gpuEntryLocks) {
   EntryStorageHelper::gpuEntryLocks = gpuEntryLocks;
}
void subop::createLowerSubOpPipeline(mlir::OpPassManager& pm) {
   pm.addPass(subop::createFoldColumnsPass());
   pm.addPass(subop::createReuseLocalPass());
   pm.addPass(subop::createSpecializeSubOpPass(true));
   pm.addPass(subop::createNormalizeSubOpPass());
   pm.addPass(subop::createPullGatherUpPass());
   pm.addPass(subop::createOrganizeExecutionStepsPass());
   pm.addPass(subop::createInlineNestedMapPass());
   pm.addNestedPass<mlir::func::FuncOp>(subop::createParallelizePass());
   pm.addPass(subop::createSpecializeParallelPass());
   pm.addPass(subop::createPrepareLoweringPass());
   pm.addPass(subop::createSplitIntoNestedExecutionStepsPass());
   pm.addPass(subop::createLowerSubOpPass());
   pm.addPass(mlir::createCanonicalizerPass());
   pm.addPass(mlir::createCSEPass());
}
void subop::registerSubOpToControlFlowConversionPasses() {
   ::mlir::registerPass([]() -> std::unique_ptr<::mlir::Pass> {
      return subop::createLowerSubOpPass();
   });
   mlir::PassPipelineRegistration<EmptyPipelineOptions>(
      "lower-subop",
      "",
      subop::createLowerSubOpPipeline);
}
