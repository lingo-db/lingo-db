#include "lingodb/compiler/Conversion/SubOpToControlFlow/SubOpToControlFlowPass.h"

#include "Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {
bool EntryStorageHelper::compressionEnabled = true;
} // namespace lingodb::compiler::subop_to_cf

using namespace lingodb::compiler::subop_to_cf;
namespace {
struct SubOpToControlFlowLoweringPass
   : public mlir::PassWrapper<SubOpToControlFlowLoweringPass, OperationPass<mlir::ModuleOp>> {
   MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SubOpToControlFlowLoweringPass)
   virtual llvm::StringRef getArgument() const override { return "lower-subop-to-cf"; }

   SubOpToControlFlowLoweringPass() {}
   void getDependentDialects(DialectRegistry& registry) const override {
      registry.insert<LLVM::LLVMDialect, db::DBDialect, scf::SCFDialect, mlir::cf::ControlFlowDialect, util::UtilDialect, memref::MemRefDialect, arith::ArithDialect, arrow::ArrowDialect, subop::SubOperatorDialect>();
   }
   void runOnOperation() final;
};

PatternList getCPUPatternList(TypeConverter& typeConverter, mlir::MLIRContext* ctxt) {
   PatternList patterns;
   PatternRegistrar registrar(patterns, typeConverter, ctxt);
   populateResultTablePatterns(registrar);
   populateSimpleStatePatterns(registrar);
   populateThreadLocalPatterns(registrar);
   populateTablePatterns(registrar);
   populateBufferPatterns(registrar);
   populateHashMapPatterns(registrar);
   populateHashMultiMapPatterns(registrar);
   populateExternalHashIndexPatterns(registrar);
   populateSortedViewPatterns(registrar);
   populateViewsPatterns(registrar);
   populateContinuousViewPatterns(registrar);
   populateHeapPatterns(registrar);
   populatePreAggregationPatterns(registrar);
   populateReducePatterns(registrar);
   populateTupleStreamPatterns(registrar);
   return patterns;
}
void handleExecutionStepCPU(PatternList& patternList, subop::ExecutionStepOp step, subop::ExecutionGroupOp executionGroup, mlir::IRMapping& mapping, mlir::TypeConverter& typeConverter) {
   // llvm::dbgs() << "[CPU] HANDLING STEP " << step << "\n";
   SubOpRewriter rewriter(patternList, step, mapping);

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
      // llvm::dbgs() << "====OP: " << *op <<"\n";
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
   typeConverter.addConversion([&](subop::SegmentTreeViewType t) -> Type {
      return util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8));
   });
   typeConverter.addConversion([&](subop::HashIndexedViewType t) -> Type {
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
      return mlir::TupleType::get(t.getContext(), {util::RefType::get(t.getContext(), mlir::IntegerType::get(ctxt, 8)), mlir::IndexType::get(t.getContext())});
   });

   //basic tuple stream manipulation

   //rewriter.rewrite(module.getBody());
   auto cpuPatternList = getCPUPatternList(typeConverter, ctxt);
   llvm::SmallVector<mlir::Operation*> toRemove;
   module->walk([&](subop::ExecutionGroupOp executionGroup) { // walk over "queries"
      mlir::IRMapping mapping;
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
            handleExecutionStepCPU(cpuPatternList, step, executionGroup, mapping, typeConverter);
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
      toRemove.push_back(executionGroup);
      return mlir::WalkResult::skip();
   });
   for (auto* op : toRemove) {
      op->dropAllReferences();
      op->dropAllDefinedValueUses();
      op->erase();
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
