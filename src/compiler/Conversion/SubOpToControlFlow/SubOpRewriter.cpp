#include "Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

mlir::gpu::GPUFuncOp SubOpRewriter::finalizeGPUKernel() {
   // We have aggregated all input types, now we need to create a function
   static uint32_t kernelId{0};
   llvm::SmallVector<mlir::Type, 4> kernelInputTypes;
   for (auto arg : kernelBlock->getArguments()) {
      kernelInputTypes.push_back(arg.getType());
   }
   atStartOf(gpuModule.getBody(), [&](SubOpRewriter& rewriter) {
      gpuStepKernel = rewriter.create<mlir::gpu::GPUFuncOp>(gpuModule.getLoc(), "kernel_" + std::to_string(kernelId++), mlir::FunctionType::get(getContext(), kernelInputTypes, {}));
   });
   gpuStepKernel.getBlocks().pop_front(); // We already have a block, no need for an implicit one.
   assert(gpuStepKernel.getBlocks().empty());
   gpuStepKernel.getBlocks().push_back(kernelBlock);
   gpuStepKernel->setAttr(mlir::gpu::GPUDialect::getKernelFuncAttrName(), builder.getUnitAttr());
   return gpuStepKernel;
}

void SubOpRewriter::atGPUStepLaunch(mlir::Location loc, const std::function<void(GPUStepLaunch&)>& fn) {
   auto wrapper = getGPUStepWrapper();
   mlir::Block* wrapperBody = &wrapper.getBody().front();
   mlir::OpBuilder::InsertionGuard guard(builder);
   builder.setInsertionPoint(stepKernelLocals.firstFreeInWrapper ? stepKernelLocals.firstFreeInWrapper : &wrapperBody->back());
   GPUStepLaunch launch;
   launch.wrapper = wrapper;
   launch.contextPtr = create<mlir::UnrealizedConversionCastOp>(loc, getLLVMPtrType(), wrapperBody->getArgument(2)).getResult(0);
   launch.gridDimX = create<mlir::arith::IndexCastOp>(loc, getIndexType(), wrapperBody->getArgument(3));
   launch.blockDimX = create<mlir::arith::IndexCastOp>(loc, getIndexType(), wrapperBody->getArgument(4));
   launch.stream = create<mlir::UnrealizedConversionCastOp>(loc, mlir::gpu::AsyncTokenType::get(getContext()), wrapperBody->getArgument(5)).getResult(0);
   launch.one = create<mlir::arith::ConstantOp>(loc, getIntegerAttr(getIndexType(), 1));
   launch.kernelArgs = stepKernelLocals.deviceArrays;
   fn(launch);
}

mlir::Value SubOpRewriter::readI32FromDevice(mlir::Location loc, mlir::Value devicePtr) {
   auto hostType = util::RefType::get(getContext(), mlir::TupleType::get(getContext(), {getI32Type()}));
   mlir::Value onHost = create<util::AllocaOp>(loc, hostType, mlir::Value());
   mlir::Value onHostI8 = create<util::GenericMemrefCastOp>(loc, getI8PtrType(), onHost);
   mlir::Value numBytes = create<mlir::arith::ConstantIndexOp>(loc, sizeof(int32_t));
   rt::DeviceMemoryFuncs::threadCopyFromGPUSync(*this, loc)({onHostI8, devicePtr, numBytes});
   return create<util::LoadElementOp>(loc, getI32Type(), onHost, 0);
}

void SubOpRewriter::setCooperativeLaunch(mlir::Location loc, bool on) {
   rt::DeviceMemoryFuncs::setCooperativeLaunch(*this, loc)({create<mlir::arith::ConstantIntOp>(loc, on, 32)});
}

void SubOpRewriter::launchGPUKernelAndWait(mlir::Location loc, mlir::gpu::GPUFuncOp kernel, llvm::StringRef timerName, mlir::gpu::KernelDim3 grid, mlir::gpu::KernelDim3 block, int32_t dynamicSharedMemBytes, mlir::ValueRange args, mlir::Value stream, bool cooperative) {
   if (cooperative) setCooperativeLaunch(loc, true);
   mlir::Value dynamicSharedMem = create<mlir::arith::ConstantIntOp>(loc, dynamicSharedMemBytes, 32);
   mlir::Value name = create<util::CreateConstVarLen>(loc, util::VarLen32Type::get(getContext()), timerName);
   mlir::Value start = create<mlir::arith::ConstantIntOp>(loc, 1, 1);
   mlir::Value stop = create<mlir::arith::ConstantIntOp>(loc, 0, 1);
   rt::DumpRuntime::kernelTimer(*this, loc)({name, start});
   mlir::Value done = create<mlir::gpu::LaunchFuncOp>(loc, kernel, grid, block, dynamicSharedMem, args, mlir::gpu::AsyncTokenType::get(getContext()), mlir::ValueRange{stream}).getAsyncToken();
   done = create<mlir::UnrealizedConversionCastOp>(loc, getI8PtrType(), done).getResult(0);
   rt::DeviceMemoryFuncs::syncStream(*this, loc)({done});
   rt::DumpRuntime::kernelTimer(*this, loc)({name, stop});
   if (cooperative) setCooperativeLaunch(loc, false);
}

bool SubOpRewriter::emitsDeviceCode() {
   if (!gpuModule) return false;
   mlir::Block* b = builder.getInsertionBlock();
   mlir::Operation* op = b ? b->getParentOp() : nullptr;
   while (op) {
      if (mlir::isa<mlir::func::FuncOp>(op)) return false;
      if (mlir::isa<mlir::gpu::GPUFuncOp, mlir::gpu::GPUModuleOp>(op)) return true;
      op = op->getParentOp();
   }
   return true; // detached chain rooted at the (future) kernel body
}

mlir::func::FuncOp SubOpRewriter::getOrCreatePrivateDeviceFunc(mlir::gpu::GPUModuleOp gpuModule, llvm::StringRef name, mlir::FunctionType type) {
   if (auto existing = gpuModule.lookupSymbol<mlir::func::FuncOp>(name)) {
      if (existing.getFunctionType() != type) {
         std::string msg;
         llvm::raw_string_ostream os(msg);
         os << "device function " << name << " declared as " << existing.getFunctionType() << " and as " << type;
         llvm::report_fatal_error(llvm::StringRef(msg));
      }
      return existing;
   }
   mlir::func::FuncOp fn;
   auto privAttr = builder.getStringAttr("private");
   atStartOf(gpuModule.getBody(), [&](SubOpRewriter& rewriter) {
      fn = rewriter.create<mlir::func::FuncOp>(gpuModule.getLoc(), name, type, privAttr, mlir::ArrayAttr{}, mlir::ArrayAttr{});
   });
   return fn;
}

mlir::Value SubOpRewriter::storeStepRequirements(mlir::Value exclude) {
   auto outerMapping = executionStepContexts.top().outerMapping;
   auto executionStep = executionStepContexts.top().executionStep;
   std::vector<mlir::Type> types = getExecutionStepParamTypes(executionStep, outerMapping, exclude);
   auto tupleType = mlir::TupleType::get(getContext(), types);
   mlir::Value contextPtr = create<util::AllocaOp>(builder.getUnknownLoc(), util::RefType::get(getContext(), tupleType), mlir::Value());
   size_t offset = 0;
   for (auto [param, arg, isThreadLocal] : llvm::zip(executionStep.getInputs(), executionStep.getSubOps().front().getArguments(), executionStep.getIsThreadLocal())) {
      if (exclude && arg == exclude && arg.hasOneUse()) continue;
      mlir::Value input = outerMapping.lookup(param);
      create<util::StoreElementOp>(builder.getUnknownLoc(), input, contextPtr, offset++);
   }
   contextPtr = create<util::GenericMemrefCastOp>(builder.getUnknownLoc(), barePtrType, contextPtr);
   return contextPtr;
}

size_t SubOpRewriter::getNumStepParams() {
   auto outerMapping = executionStepContexts.top().outerMapping;
   auto executionStep = executionStepContexts.top().executionStep;
   return getExecutionStepParamTypes(executionStep, outerMapping).size();
}

mlir::TupleType SubOpRewriter::getStepParamsTupleTypeWithExtras(llvm::ArrayRef<mlir::Type> extraTypes) {
   auto outerMapping = executionStepContexts.top().outerMapping;
   auto executionStep = executionStepContexts.top().executionStep;
   auto types = getExecutionStepParamTypes(executionStep, outerMapping);
   types.insert(types.end(), extraTypes.begin(), extraTypes.end());
   return mlir::TupleType::get(getContext(), types);
}

mlir::Value SubOpRewriter::storeStepRequirementsGPU(llvm::ArrayRef<mlir::Value> extras) {
   auto outerMapping = executionStepContexts.top().outerMapping;
   auto executionStep = executionStepContexts.top().executionStep;
   auto loc = executionStep->getLoc();
   auto* ctxt = executionStep->getContext();
   std::vector<mlir::Type> types = getExecutionStepParamTypes(executionStep, outerMapping);
   for (auto e : extras) types.push_back(e.getType());
   mlir::TupleType tupleType = mlir::TupleType::get(ctxt, types);
   util::RefType tupleRefType = util::RefType::get(ctxt, tupleType);
   mlir::Value contextPtrCPU = create<util::AllocaOp>(loc, tupleRefType, mlir::Value());
   mlir::Value tupleTySize = create<util::SizeOfOp>(loc, getIndexType(), tupleType);
   mlir::Value contextPtrGPU = rt::DeviceMemoryFuncs::getPtrForArray(*this, loc)({tupleTySize})[0];
   contextPtrGPU = create<util::GenericMemrefCastOp>(loc, tupleRefType, contextPtrGPU);
   size_t offset{0};
   for (auto param : executionStep.getInputs()) {
      mlir::Value input = outerMapping.lookup(param);
      auto memberRef = create<util::TupleElementPtrOp>(loc, util::RefType::get(ctxt, input.getType()), contextPtrCPU, offset++);
      create<util::StoreOp>(loc, input, memberRef, mlir::Value());
   }
   for (auto extraValue : extras) {
      auto memberRef = create<util::TupleElementPtrOp>(loc, util::RefType::get(ctxt, extraValue.getType()), contextPtrCPU, offset++);
      create<util::StoreOp>(loc, extraValue, memberRef, mlir::Value());
   }
   rt::DeviceMemoryFuncs::threadSendToGPUSync(*this, loc)({contextPtrCPU, contextPtrGPU, tupleTySize});
   return contextPtrGPU;
}

mlir::Value SubOpRewriter::loadGPUStepContext(mlir::Location loc, mlir::TypeConverter* typeConverter) {
   mlir::Value contextArg = getGPUKernelBody()->addArgument(getLLVMPtrType(), loc);
   mlir::Value context = create<mlir::UnrealizedConversionCastOp>(loc, getI8PtrType(), contextArg).getResult(0);
   loadStepRequirements(context, typeConverter);
   return context;
}

void SubOpRewriter::finalizeAndLaunchGPUKernel(mlir::Location loc, int32_t dynamicSharedMemBytes, const std::function<std::vector<mlir::Value>(GPUStepLaunch&)>& ownArgs) {
   mlir::gpu::GPUFuncOp kernel = finalizeGPUKernel();
   atGPUStepLaunch(loc, [&](GPUStepLaunch& launch) {
      std::vector<mlir::Value> kernelArgs = launch.kernelArgs;
      std::vector<mlir::Value> own = ownArgs ? ownArgs(launch) : std::vector<mlir::Value>{launch.contextPtr};
      kernelArgs.insert(kernelArgs.end(), own.begin(), own.end());
      const auto block = mlir::gpu::KernelDim3{.x = launch.blockDimX, .y = launch.one, .z = launch.one};
      const auto grid = mlir::gpu::KernelDim3{.x = launch.gridDimX, .y = launch.one, .z = launch.one};
      launchGPUKernelAndWait(loc, kernel, kernel.getName(), grid, block, dynamicSharedMemBytes, kernelArgs, launch.stream);
   });
}

mlir::Value SubOpRewriter::storeGPUStepContext(mlir::Location loc, llvm::ArrayRef<mlir::Value> extras) {
   return create<util::GenericMemrefCastOp>(loc, getI8PtrType(), storeStepRequirementsGPU(extras));
}

void SubOpRewriter::callGPUStepWrapper(mlir::Location loc, mlir::Value context, mlir::Value gridDimX, mlir::Value blockDimX, mlir::Value stream, bool cooperative) {
   mlir::Value noBatches = create<util::InvalidRefOp>(loc, getI8PtrType());
   mlir::Value zeroBatches = create<mlir::arith::ConstantIntOp>(loc, 0, 32);
   if (cooperative) setCooperativeLaunch(loc, true);
   create<mlir::func::CallOp>(loc, getGPUStepWrapper(), mlir::ValueRange{noBatches, zeroBatches, context, gridDimX, blockDimX, stream});
   if (cooperative) setCooperativeLaunch(loc, false);
}

void SubOpRewriter::cleanup() {
   for (auto* op : toErase) {
      op->dropAllReferences();
      op->dropAllUses();
      op->dropAllDefinedValueUses();
      op->remove();
      op->erase();
   }
}

SubOpRewriter::Guard SubOpRewriter::loadStepRequirements(mlir::Value contextPtr, mlir::TypeConverter* typeConverter, mlir::Value exclude) {
   auto loc = builder.getUnknownLoc();
   // Maps arguments to the parameters loaded from contextPtr. Returns rewriter with a new IRMapping.
   auto outerMapping = executionStepContexts.top().outerMapping;
   auto executionStep = executionStepContexts.top().executionStep;
   std::vector<mlir::Type> types = getExecutionStepParamTypes(executionStep, outerMapping, exclude);
   auto tupleType = mlir::TupleType::get(getContext(), types);
   contextPtr = create<util::GenericMemrefCastOp>(builder.getUnknownLoc(), util::RefType::get(getContext(), tupleType), contextPtr);
   Guard guard(*this);
   size_t offset = 0;
   for (auto [param, arg, isThreadLocal] : llvm::zip(executionStep.getInputs(), executionStep.getSubOps().front().getArguments(), executionStep.getIsThreadLocal())) {
      if (exclude && arg == exclude && arg.hasOneUse()) continue;
      mlir::Value input = outerMapping.lookup(param);
      mlir::Value value = create<util::LoadElementOp>(builder.getUnknownLoc(), input.getType(), contextPtr, offset++);
      if (mlir::cast<mlir::BoolAttr>(isThreadLocal).getValue()) {
         if (auto klType = mlir::dyn_cast<subop::KernelLocalType>(param.getType())) {
            // GPU persistent kernel-local: resolve this worker's slot and lazily construct it on
            // first touch (marker-gated). Replaces the dedicated ahead-of-time init kernel.
            assert(queryState.kernelLocalInfos.count(param) && "kernel-local handle not lowered before use");
            auto slot = resolveKernelLocalSlot(*this, value, klType, queryState.kernelLocalInfos[param], typeConverter, loc, KLInitMode::Construct);
            value = create<util::GenericMemrefCastOp>(loc, typeConverter->convertType(arg.getType()), slot.statePtr);
         } else {
            value = rt::ThreadLocal::getLocal(builder, loc)({value})[0];
            value = create<util::GenericMemrefCastOp>(loc, typeConverter->convertType(arg.getType()), value);
         }
      }
      map(arg, value);
   }
   return guard;
}

mlir::Value SubOpRewriter::getMapped(mlir::Value v) {
   for (auto it = valueMapping.rbegin(); it != valueMapping.rend(); it++) {
      if (it->contains(v)) {
         return getMapped(it->lookup(v));
      }
   }
   return v;
}

void SubOpRewriter::registerOpInserted(mlir::Operation* op) {
   if (op->getDialect()->getNamespace() == "subop") {
      toRewrite.push_back(op);
   } else {
      op->walk([&](mlir::Operation* nestedOp) {
         if (nestedOp->getDialect()->getNamespace() != "subop") {
            for (auto& operand : nestedOp->getOpOperands()) {
               operand.set(getMapped(operand.get()));
            }
         }
      });
   }
}

void SubOpRewriter::eraseOp(Operation* op) {
   assert(!isErased.contains(op));
   toErase.push_back(op);
   isErased.insert(op);
}

void SubOpRewriter::replaceOp(Operation* op, ValueRange newValues) {
   assert(op->getNumResults() == newValues.size());
   for (auto z : llvm::zip(op->getResults(), newValues)) {
      valueMapping[0].map(std::get<0>(z), std::get<1>(z));
   }
   eraseOp(op);
}

mlir::Block* SubOpRewriter::cloneBlock(mlir::Block* block, IRMapping& mapping) {
   mlir::Block* clonedBlock = new mlir::Block;
   for (auto arg : block->getArguments()) {
      auto clonedArg = clonedBlock->addArgument(arg.getType(), arg.getLoc());
      mapping.map(arg, clonedArg);
   }
   atStartOf(clonedBlock, [&](SubOpRewriter& rewriter) {
      for (auto& op : block->getOperations()) {
         rewriter.builder.insert(clone(&op, mapping));
      }
   });

   return clonedBlock;
}

mlir::Operation* SubOpRewriter::clone(mlir::Operation* op, IRMapping& mapping) {
   auto* cloned = op->cloneWithoutRegions(mapping);
   for (auto r : llvm::zip(op->getRegions(), cloned->getRegions())) {
      for (auto& b : std::get<0>(r).getBlocks()) {
         std::get<1>(r).push_back(cloneBlock(&b, mapping));
      }
   }

   return cloned;
}

subop::InFlightOp SubOpRewriter::createInFlight(ColumnMapping mapping) {
   auto newInFlight = mapping.createInFlight(builder);
   inFlightTupleStreams[newInFlight] = InFlightTupleStream{mlir::cast<subop::InFlightOp>(newInFlight.getDefiningOp()), mapping};
   return mlir::cast<subop::InFlightOp>(newInFlight.getDefiningOp());
}

void SubOpRewriter::replaceTupleStream(mlir::Value tupleStream, ColumnMapping& mapping) {
   mlir::Value newInFlight = builder.create<subop::InFlightOp>(builder.getUnknownLoc(), mlir::ValueRange{}, mlir::ArrayAttr::get(getContext(), {}));
   eraseOp(newInFlight.getDefiningOp());
   inFlightTupleStreams[tupleStream] = InFlightTupleStream{mlir::cast<subop::InFlightOp>(newInFlight.getDefiningOp()), std::move(mapping)};
   if (auto* definingOp = tupleStream.getDefiningOp()) {
      eraseOp(definingOp);
   }
}

void SubOpRewriter::rewrite(mlir::Operation* op, mlir::Operation* before) {
   if (isErased.contains(op)) return;
   if (before) {
      builder.setInsertionPoint(before);
   } else {
      builder.setInsertionPoint(op);
   }
   for (auto& p : patternList.patterns[op->getName()]) { //todo: ordering
      if (p->matchAndRewrite(op, *this).succeeded()) {
         llvm::SmallVector<mlir::Operation*> localRewrite = std::move(toRewrite);
         for (auto* r : localRewrite) {
            if (shouldRewrite(r)) {
               rewrite(r);
            }
         }
         return;
      }
   }
   op->dump();
   llvm::dbgs() << "Could not rewrite" << op->getName() << "\n";
   assert(false);
}

bool SubOpRewriter::shouldRewrite(mlir::Operation* op) {
   if (op->getDialect()->getNamespace() == "subop") {
      return true;
   }
   if (auto unrealizedCast = mlir::dyn_cast_or_null<mlir::UnrealizedConversionCastOp>(op)) {
      return llvm::any_of(unrealizedCast.getOutputs().getTypes(), [&](mlir::Type t) {
                return t.getDialect().getNamespace() == "subop";
             }) ||
         llvm::any_of(unrealizedCast.getInputs().getTypes(), [&](mlir::Type t) {
                return t.getDialect().getNamespace() == "subop";
             });
   }
   return false;
}

void SubOpRewriter::insertAndRewrite(mlir::Operation* op) {
   builder.insert(op);
   if (op->getDialect()->getNamespace() == "subop") {
      rewrite(op);
   }
}

} // namespace lingodb::compiler::subop_to_cf
