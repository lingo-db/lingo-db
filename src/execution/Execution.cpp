#include "lingodb/execution/Execution.h"

#include "lingodb/catalog/IndexCatalogEntry.h"
#include "lingodb/catalog/TableCatalogEntry.h"
#include "lingodb/compiler/Conversion/ArrowToStd/ArrowToStd.h"
#include "lingodb/compiler/Conversion/DBToStd/DBToStd.h"
#include "lingodb/compiler/Conversion/PyInterpLowering/PyInterpLoweringPass.h"
#include "lingodb/compiler/Conversion/RelAlgToSubOp/RelAlgToSubOpPass.h"
#include "lingodb/compiler/Conversion/SubOpToControlFlow/SubOpToControlFlowPass.h"
#include "lingodb/compiler/Dialect/RelAlg/Passes.h"
#include "lingodb/compiler/Dialect/SubOperator/SubOperatorOps.h"
#include "lingodb/compiler/Dialect/SubOperator/Transforms/Passes.h"
#include "lingodb/compiler/helper.h"
#include "lingodb/execution/BaselineBackend.h"
#include "lingodb/execution/CBackend.h"
#include "lingodb/execution/LLVMBackends.h"
#include "lingodb/runtime/DataSourceIteration.h"
#include "lingodb/runtime/ExternalDataSourceProperty.h"
#include "lingodb/runtime/storage/TableStorage.h"
#include "lingodb/scheduler/Tasks.h"
#include "lingodb/utility/Setting.h"
#include "lingodb/utility/Tracer.h"

#include "mlir/InitAllPasses.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/ADT/ScopeExit.h"

#include <chrono>
#include <sstream>
#include <stack>
#include <unordered_set>
namespace {
namespace utility = lingodb::utility;
utility::GlobalSetting<std::string> executionModeSetting("system.execution_mode", "DEFAULT");
utility::GlobalSetting<std::string> subopOptPassesSetting("system.subop.opt", "ReuseLocal,Specialize,PullGatherUp,Compression");
utility::GlobalSetting<bool> cleanupAfterSubOp("system.opt.cleanup_after_subop", false);
utility::GlobalSetting<bool> cleanupAfterImperative("system.opt.cleanup_after_imperative", false);
utility::Tracer::Event queryOptimizationEvent("Compilation", "Query Opt.");
utility::Tracer::Event lowerRelalgEvent("Compilation", "Lower RelAlg");
utility::Tracer::Event lowerSubOpEvent("Compilation", "Lower SubOp");
utility::Tracer::Event lowerImperativeEvent("Compilation", "Lower DB");
utility::Tracer::Event loadIndicesEvent("Compilation", "Lower DB");
} // end anonymous namespace
namespace lingodb::execution {
using namespace lingodb::compiler::dialect;
class DefaultQueryOptimizer : public QueryOptimizer {
   relalg::PlannerOptions plannerOptions;

   public:
   explicit DefaultQueryOptimizer(const relalg::PlannerOptions& plannerOptions) : plannerOptions(plannerOptions) {}

   private:
   void optimize(mlir::ModuleOp& moduleOp) override {
      auto start = std::chrono::high_resolution_clock::now();
      utility::Tracer::Trace trace(queryOptimizationEvent);
      mlir::PassManager pm(moduleOp.getContext());
      pm.enableVerifier(verify);
      addLingoDBInstrumentation(pm, getSerializationState());
      //pm.addPass(mlir::createInlinerPass());
      //pm.addPass(mlir::createSymbolDCEPass());
      relalg::createQueryOptPipeline(pm, catalog, plannerOptions);
      if (mlir::failed(pm.run(moduleOp))) {
         error.emit() << " Query Optimization failed";
      }
      auto end = std::chrono::high_resolution_clock::now();
      timing["QOpt"] = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0;
   }
};
class RelAlgLoweringStep : public LoweringStep {
   relalg::PlannerOptions plannerOptions;

   public:
   explicit RelAlgLoweringStep(const relalg::PlannerOptions& plannerOptions) : plannerOptions(plannerOptions) {}

   private:
   std::string getShortName() const override {
      return "subop";
   }
   void implement(mlir::ModuleOp& moduleOp) override {
      utility::Tracer::Trace trace(lowerRelalgEvent);

      auto startLowerRelAlg = std::chrono::high_resolution_clock::now();
      mlir::PassManager lowerRelAlgPm(moduleOp->getContext());
      lowerRelAlgPm.enableVerifier(verify);
      addLingoDBInstrumentation(lowerRelAlgPm, getSerializationState());
      relalg::createLowerRelAlgToSubOpPipeline(lowerRelAlgPm, plannerOptions);
      if (mlir::failed(lowerRelAlgPm.run(moduleOp))) {
         error.emit() << "Lowering of RelAlg to Sub-Operators failed";
         return;
      }
      auto endLowerRelAlg = std::chrono::high_resolution_clock::now();
      timing["lowerRelAlg"] = std::chrono::duration_cast<std::chrono::microseconds>(endLowerRelAlg - startLowerRelAlg).count() / 1000.0;
      utility::Tracer::Trace indexLoadingTrace(loadIndicesEvent);
      // Load the required tables/indices for the query
      moduleOp.walk([&](mlir::Operation* op) {
         if (auto getExternalOp = mlir::dyn_cast_or_null<subop::GetExternalOp>(*op)) {
            auto* catalog = getCatalog();

            std::string dataSourceRaw = getExternalOp.getDescr().str();
            auto dataSource = lingodb::utility::deserializeFromHexString<runtime::ExternalDatasourceProperty>(dataSourceRaw);

            if (!dataSource.tableName.empty()) {
               if (auto relation = catalog->getTypedEntry<lingodb::catalog::TableCatalogEntry>(dataSource.tableName)) {
                  relation.value()->ensureFullyLoaded();
               }
            }
            if (!dataSource.index.empty()) {
               if (auto relation = catalog->getTypedEntry<lingodb::catalog::IndexCatalogEntry>(dataSource.index)) {
                  relation.value()->ensureFullyLoaded();
               }
               if (auto relation = catalog->getTypedEntry<lingodb::catalog::TableCatalogEntry>(dataSource.tableName)) {
                  relation.value()->ensureFullyLoaded();
               }
            }
         }
      });
   }
};
class SubOpLoweringStep : public LoweringStep {
   bool withGPU;

   public:
   SubOpLoweringStep(bool withGPU) : withGPU(withGPU) {}

   protected:
   std::string getShortName() const override {
      return "hl-imperative";
   }
   void implement(mlir::ModuleOp& moduleOp) override {
      utility::Tracer::Trace trace(lowerSubOpEvent);
      auto startLowerSubOp = std::chrono::high_resolution_clock::now();
      mlir::PassManager optSubOpPm(moduleOp->getContext());
      optSubOpPm.enableVerifier(verify);
      addLingoDBInstrumentation(optSubOpPm, getSerializationState());
      std::unordered_set<std::string> enabledPasses = {};

      enabledPasses.clear();
      std::stringstream configList(subopOptPassesSetting.getValue());
      std::string optPass;
      while (std::getline(configList, optPass, ',')) {
         enabledPasses.insert(optPass);
      }
      if (withGPU) {
         optSubOpPm.addPass(subop::createTagHeapOpsPass());
      }
      optSubOpPm.addPass(subop::createFoldColumnsPass());
      optSubOpPm.addPass(subop::createCommonPiplineEliminationPass());
      if (enabledPasses.contains("ReuseLocal"))
         optSubOpPm.addPass(subop::createReuseLocalPass());
      optSubOpPm.addPass(subop::createSpecializeSubOpPass(enabledPasses.contains("Specialize"), withGPU));
      optSubOpPm.addPass(subop::createNormalizeSubOpPass());
      if (enabledPasses.contains("PullGatherUp")) {
         optSubOpPm.addPass(subop::createPullGatherUpPass());
         if (withGPU) {
            optSubOpPm.addPass(subop::createInsertGPUWarpBuffersPass());
         }
      }
      optSubOpPm.addPass(subop::createOrganizeExecutionStepsPass());
      optSubOpPm.addPass(subop::createInlineNestedMapPass());
      if (!moduleOp->hasAttr("subop.sequential")) {
         optSubOpPm.addNestedPass<mlir::func::FuncOp>(subop::createParallelizePass());
         optSubOpPm.addPass(subop::createSpecializeParallelPass());
      }
      if (withGPU) {
         optSubOpPm.addPass(subop::createSplitToDevicesPass());
         optSubOpPm.addNestedPass<mlir::func::FuncOp>(subop::createParallelizeGPUPass());
         optSubOpPm.addPass(subop::createSpecializeGPUPass());
      }
      optSubOpPm.addPass(subop::createPrepareLoweringPass());
#if ENABLE_REFCOUNT == 1
      optSubOpPm.addPass(subop::createMemoryMgmtPass());
#endif
      optSubOpPm.addPass(subop::createSplitIntoNestedExecutionStepsPass());
      if (mlir::failed(optSubOpPm.run(moduleOp))) {
         error.emit() << "Lowering of Sub-Operators to imperative operations failed";
         return;
      }
      snapshotImportantStep("subop-opt", moduleOp, getSerializationState());

      mlir::PassManager lowerSubOpPm(moduleOp->getContext());
      lowerSubOpPm.enableVerifier(verify);
      addLingoDBInstrumentation(lowerSubOpPm, getSerializationState());

      subop::setCompressionEnabled(enabledPasses.contains("Compression"));
      subop::setGPUEntryLocks(withGPU);
      lowerSubOpPm.addPass(subop::createLowerSubOpPass());
      if (cleanupAfterSubOp.getValue()) {
         lowerSubOpPm.addPass(lingodb::compiler::createCanonicalizerPass());
         lowerSubOpPm.addPass(mlir::createCSEPass());
      }
      if (mlir::failed(lowerSubOpPm.run(moduleOp))) {
         error.emit() << "Lowering of Sub-Operators to imperative operations failed";
         return;
      }
      auto endLowerSubOp = std::chrono::high_resolution_clock::now();
      timing["lowerSubOp"] = std::chrono::duration_cast<std::chrono::microseconds>(endLowerSubOp - startLowerSubOp).count() / 1000.0;
#if GPU_ENABLED == 1
      // The scanned tables go to the device here, during compilation, as on amd-gpu-tpcds, for every
      // GPU backend: uploaded right before the execution, the first scan kernel of a query runs ~10us
      // slower (measured on NVIDIA). Columns that earlier queries left on the device may be evicted to
      // make room; this query's are pinned.
      if (auto* executionContext = runtime::getCurrentExecutionContext(); withGPU && executionContext) {
         auto uploadStart = std::chrono::high_resolution_clock::now();
         auto& gpuManager = executionContext->getGPUMemManager();
         gpuManager.beginQuery();
         try {
            if (auto scans = moduleOp->getAttrOfType<mlir::ArrayAttr>(subop::gpuTableScansAttrName)) {
               for (auto scan : scans.getAsRange<mlir::ArrayAttr>()) {
                  runtime::DataSource::preloadForGPUScan(*executionContext, mlir::cast<mlir::StringAttr>(scan[0]).getValue().str(), mlir::cast<mlir::StringAttr>(scan[1]).getValue().str());
               }
            }
            gpuManager.releaseStaleArrays();
         } catch (const std::exception& e) {
            error.emit() << "Could not load the scanned tables to the GPU: " << e.what();
            return;
         }
         timing["gpuTableUpload"] = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::high_resolution_clock::now() - uploadStart).count() / 1000.0;
      }
#endif
   }
};
class DefaultImperativeLowering : public LoweringStep {
   std::string getShortName() const override {
      return "ll-imperative";
   }
   void implement(mlir::ModuleOp& moduleOp) override {
      utility::Tracer::Trace trace(lowerImperativeEvent);
      auto startLowerDB = std::chrono::high_resolution_clock::now();
      mlir::PassManager lowerDBPm(moduleOp->getContext());
      lowerDBPm.enableVerifier(verify);
      addLingoDBInstrumentation(lowerDBPm, getSerializationState());
      db::createLowerDBPipeline(lowerDBPm);
      if (mlir::failed(lowerDBPm.run(moduleOp))) {
         error.emit() << "Lowering of imperative db operations failed";
         return;
      }
      auto endLowerDB = std::chrono::high_resolution_clock::now();
      auto startLowerArrow = std::chrono::high_resolution_clock::now();
      mlir::PassManager lowerArrowPm(moduleOp->getContext());
      lowerArrowPm.enableVerifier(verify);
      addLingoDBInstrumentation(lowerArrowPm, getSerializationState());
      lowerArrowPm.addPass(arrow::createLowerToStdPass());
      lowerArrowPm.addPass(py_interp::createLowerToStdPass());
      if (cleanupAfterImperative.getValue()) {
         lowerArrowPm.addPass(lingodb::compiler::createCanonicalizerPass());
         lowerArrowPm.addPass(mlir::createLoopInvariantCodeMotionPass());
         lowerArrowPm.addPass(mlir::createCSEPass());
      }
      if (mlir::failed(lowerArrowPm.run(moduleOp))) {
         error.emit() << "Lowering of arrow failed";
         return;
      }
      auto endLowerArrow = std::chrono::high_resolution_clock::now();
      timing["lowerDB"] = std::chrono::duration_cast<std::chrono::microseconds>(endLowerDB - startLowerDB).count() / 1000.0;
      timing["lowerArrow"] = std::chrono::duration_cast<std::chrono::microseconds>(endLowerArrow - startLowerArrow).count() / 1000.0;
   }
};
ExecutionMode getExecutionMode() {
   ExecutionMode runMode;
   if constexpr (RUN_QUERIES_WITH_PERF) {
      runMode = ExecutionMode::PERF;
   } else {
      runMode = ExecutionMode::DEFAULT;
   }
   std::string mode = executionModeSetting.getValue();
   if (mode == "PERF") {
      runMode = ExecutionMode::PERF;
   } else if (mode == "CHEAP") {
      runMode = ExecutionMode::CHEAP;
   } else if (mode == "DEFAULT") {
      runMode = ExecutionMode::DEFAULT;
   } else if (mode == "DEBUGGING") {
      runMode = ExecutionMode::DEBUGGING;
   } else if (mode == "SPEED") {
      std::cout << "using speed mode" << std::endl;
      runMode = ExecutionMode::SPEED;
   } else if (mode == "C") {
      runMode = ExecutionMode::C;
   }
#if GPU_ENABLED == 1
   else if (mode == "GPU") {
      runMode = ExecutionMode::GPU;
   }
#endif
#if BASELINE_ENABLED == 1
   else if (mode == "BASELINE") {
      runMode = ExecutionMode::BASELINE;
   } else if (mode == "BASELINE_SPEED") {
      runMode = ExecutionMode::BASELINE_SPEED;
   }
#else
   else if (mode == "BASELINE" || mode == "BASELINE_SPEED") {
      std::cerr << "Baseline mode is not enabled in this build" << std::endl;
      exit(1);
   }
#endif
   else if (mode == "NONE") {
      runMode = ExecutionMode::NONE;
   } else {
      std::cerr << "Unknown execution mode: " << mode << std::endl;
      exit(1);
   }
   return runMode;
}

class DefaultQueryExecuter : public QueryExecuter {
   mlir::MLIRContext* context = nullptr;
   template <Error::ErrorPhase P>
   bool handleError(Error& e) {
      error->setErrorPhase(P);
      if (e) {
         if (exitOnError) {
            constexpr const char* phaseName =
               (P == Error::frontend)       ? "FRONTEND" :
               (P == Error::optimizer)      ? "OPTIMIZER" :
               (P == Error::tuple_tracking) ? "TUPLE_TRACKING" :
               (P == Error::lowering)       ? "LOWERING" :
                                              "BACKEND";
            std::cerr << phaseName << ": " << e.getMessage() << std::endl;
            exit(1);
         } else {
            error->emit() << e.getMessage();
            return true;
         }
      }
      return false;
   }
   void handleTiming(const std::unordered_map<std::string, double>& timing) {
      if (queryExecutionConfig->timingProcessor) {
         queryExecutionConfig->timingProcessor->addTiming(timing);
      }
   }

   public:
   using QueryExecuter::QueryExecuter;
   void execute() override {
      if (!executionContext) {
         std::cerr << "Execution Context is missing" << std::endl;
         exit(1);
      }
      auto* catalog = executionContext->getSession().getCatalog().get();
#if GPU_ENABLED == 1
      // Let the device memory manager reclaim the query's memory on every exit from execute()
      // (after the result processor below has read the results), while the query's task runs:
      // not in ~ExecutionContext, which the scheduler may run only after the Session is gone.
      // It runs during unwinding too, where a second exception would terminate: reported instead.
      // Until a GPU query of the session has created the manager, this does nothing.
      auto resetGPUState = llvm::make_scope_exit([&]() {
         try {
            executionContext->getSession().resetGPUStateForQuery();
         } catch (const std::exception& e) {
            std::cerr << "resetting the GPU state after the query failed: " << e.what() << std::endl;
         }
      });
#endif

      if (!queryExecutionConfig->frontend) {
         std::cerr << "Frontend is missing" << std::endl;
         exit(1);
      }
      auto start = std::chrono::high_resolution_clock::now();
      auto& frontend = *queryExecutionConfig->frontend;
      bool useLLVM = queryExecutionConfig->executionBackend && queryExecutionConfig->executionBackend->isLLVMBased();
      auto& systemContext = scheduler::getSystemContext();
      {
         std::lock_guard<std::mutex> lock(systemContext.contextStackMutex);
         if (useLLVM) {
            if (!systemContext.llvmContextStack.empty()) {
               context = systemContext.llvmContextStack.top();
               systemContext.llvmContextStack.pop();
            }
         } else {
            if (!systemContext.noLlvmContextStack.empty()) {
               context = systemContext.noLlvmContextStack.top();
               systemContext.noLlvmContextStack.pop();
            }
         }
      }
      if (!context) {
         context = new mlir::MLIRContext();
         execution::initializeContext(*context, useLLVM);
      }
      frontend.setContext(context);
      frontend.setCatalog(catalog);
      scheduler::enqueueTask(std::make_unique<scheduler::SimpleTask>([useLLVM]() {
         auto& systemContext = scheduler::getSystemContext();
         mlir::MLIRContext* context = new mlir::MLIRContext();
         execution::initializeContext(*context, useLLVM);
         std::lock_guard<std::mutex> lock(systemContext.contextStackMutex);
         if (useLLVM) {
            systemContext.llvmContextStack.push(context);
         } else {
            systemContext.noLlvmContextStack.push(context);
         }
      }));
      if (data) {
         frontend.loadFromString(data.value());
      } else if (file) {
         frontend.loadFromFile(file.value());
      } else {
         std::cerr << "Must provide file or string!" << std::endl;
         exit(1);
      }
      auto end = std::chrono::high_resolution_clock::now();
      auto frontendTime = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0;

      handleTiming({{"frontend", frontendTime}});

      auto serializationState = std::make_shared<SnapshotState>();
      serializationState->serialize = true;
      if (handleError<Error::ErrorPhase::frontend>(frontend.getError())) return;
      mlir::ModuleOp& moduleOp = *queryExecutionConfig->frontend->getModule();
      snapshotImportantStep("canonical", moduleOp, serializationState);
      if (queryExecutionConfig->queryOptimizer) {
         auto& queryOptimizer = *queryExecutionConfig->queryOptimizer;
         queryOptimizer.setCatalog(catalog);
         queryOptimizer.setSerializationState(serializationState);
         queryOptimizer.optimize(moduleOp);
         if (handleError<Error::ErrorPhase::optimizer>(queryOptimizer.getError())) return;
         handleTiming(queryOptimizer.getTiming());
         if (queryExecutionConfig->trackTupleCount) {
            mlir::PassManager pm(moduleOp.getContext());
            pm.addPass(relalg::createTrackTuplesPass());
            if (pm.run(moduleOp).failed()) {
               Error e;
               e.emit() << "createTrackTuplesPass failed";
               if (handleError<Error::ErrorPhase::tuple_tracking>(e)) return;
            }
         }
         snapshotImportantStep("qopt", moduleOp, serializationState);
      }

      bool parallelismEnabled = scheduler::getNumWorkers() != 1 && queryExecutionConfig->parallel;
      if (!frontend.isParallelismAllowed() || !parallelismEnabled) {
         moduleOp->setAttr("subop.sequential", mlir::UnitAttr::get(moduleOp->getContext()));
         //numThreads = 1;
      }
      for (auto& loweringStepPtr : queryExecutionConfig->loweringSteps) {
         auto& loweringStep = *loweringStepPtr;
         loweringStep.setCatalog(catalog);
         loweringStep.setSerializationState(serializationState);
         loweringStep.implement(moduleOp);
         snapshotImportantStep(loweringStep.getShortName(), moduleOp, serializationState);
         if (handleError<Error::ErrorPhase::lowering>(loweringStep.getError())) return;
         handleTiming(loweringStep.getTiming());
      }
      if (queryExecutionConfig->executionBackend) {
         auto& executionBackend = *queryExecutionConfig->executionBackend;
         executionBackend.setSerializationState(serializationState);
         executionBackend.execute(moduleOp, executionContext.get());
#ifdef TRACER
         utility::Tracer::dump();
#endif
         if (handleError<Error::ErrorPhase::backend>(executionBackend.getError())) return;
         handleTiming(executionBackend.getTiming());
         if (queryExecutionConfig->resultProcessor) {
            auto& resultProcessor = *queryExecutionConfig->resultProcessor;
            resultProcessor.process(executionContext.get());
         }
      }
      if (queryExecutionConfig->timingProcessor) {
         queryExecutionConfig->timingProcessor->process();
      }
   }
   virtual ~DefaultQueryExecuter() {
      queryExecutionConfig.reset();
      if (context) {
         delete context;
      }
   }
};

std::unique_ptr<QueryExecutionConfig> createQueryExecutionConfig(execution::ExecutionMode runMode, bool sqlInput) {
   auto config = std::make_unique<QueryExecutionConfig>();
   if (sqlInput) {
      config->frontend = createSQLFrontend();
   } else {
      config->frontend = createMLIRFrontend();
   }
   // In GPU mode the steps that stay on the host run sequentially.
   config->parallel = !(GPU_ENABLED && runMode == ExecutionMode::GPU);
   // What the planner produces for the GPU backend (relalg::PlannerOptions). The other modes of a GPU
   // build plan as a CPU-only build does.
   relalg::PlannerOptions plannerOptions;
   if (GPU_ENABLED && runMode == ExecutionMode::GPU) {
      plannerOptions.buildSideGroupJoinAggregates = true;
      plannerOptions.baseTableRestrictions = false; // the GPU table scan applies none
      plannerOptions.indexJoins = false; // the persistent hash indices stay on the host
      plannerOptions.markSingleMatchJoins = true;
      plannerOptions.markSelectiveProbes = true;
      // LINGODB_DISABLE_GROUPJOIN: plain joins and aggregations instead, to compare against.
      plannerOptions.groupJoins = std::getenv("LINGODB_DISABLE_GROUPJOIN") == nullptr;
   }
   config->queryOptimizer = std::make_unique<DefaultQueryOptimizer>(plannerOptions);
   config->loweringSteps.emplace_back(std::make_unique<RelAlgLoweringStep>(plannerOptions));
   // A GPU build places steps on the GPU only in GPU mode; the other modes lower for the CPU.
   config->loweringSteps.emplace_back(std::make_unique<SubOpLoweringStep>(GPU_ENABLED && runMode == ExecutionMode::GPU));
   config->loweringSteps.emplace_back(std::make_unique<DefaultImperativeLowering>());
#if defined(ASAN_ACTIVE)
   if (runMode == ExecutionMode::DEBUGGING) {
      std::cerr << "ASAN is not supported in DEBUGGING mode. Switching to C mode" << std::endl;
      runMode = ExecutionMode::C;
   }
#endif
   if (runMode == ExecutionMode::CHEAP) {
      config->executionBackend = createDefaultLLVMBackend(false);
   } else if (runMode == ExecutionMode::DEBUGGING) {
      config->executionBackend = createLLVMDebugBackend();
   } else if (runMode == ExecutionMode::C) {
      config->executionBackend = createCBackend();
   } else if (runMode == ExecutionMode::PERF) {
      config->executionBackend = createLLVMProfilingBackend();
   } else if (runMode == ExecutionMode::GPU) {
#if GPU_ENABLED == 1
      config->executionBackend = createGPUBackend();
#endif
   } else if (runMode == ExecutionMode::BASELINE || runMode == ExecutionMode::BASELINE_SPEED) {
#if BASELINE_ENABLED == 1
      config->executionBackend = createBaselineBackend();
#else
      std::cerr << "Baseline mode is not enabled in this build" << std::endl;
#endif
   } else if (runMode != ExecutionMode::NONE) {
      config->executionBackend = createDefaultLLVMBackend();
   }
   config->resultProcessor = execution::createTablePrinter();
   if (runMode == ExecutionMode::SPEED || runMode == ExecutionMode::BASELINE_SPEED || runMode == ExecutionMode::CHEAP) {
      config->queryOptimizer->disableVerification();
      config->executionBackend->disableVerification();
      for (auto& loweringStep : config->loweringSteps) {
         loweringStep->disableVerification();
      }
      config->executionBackend->disableVerification();
   }
   return config;
}

std::unique_ptr<QueryExecuter> QueryExecuter::createDefaultExecuter(std::unique_ptr<QueryExecutionConfig> queryExecutionConfig, runtime::Session& session) {
   return std::make_unique<DefaultQueryExecuter>(std::move(queryExecutionConfig), session.createExecutionContext());
}

} // namespace lingodb::execution
