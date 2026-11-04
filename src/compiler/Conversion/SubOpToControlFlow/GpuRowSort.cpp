#include "GpuRowSort.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

func::FuncOp GpuRowSort::threadgroupComparator() {
   gpu::GPUModuleOp gpuModule = rewriter.getGPUModule();
   std::string name = (cmpFn.getName() + "_threadgroup").str();
   if (auto existing = gpuModule.lookupSymbol<func::FuncOp>(name)) return existing;
   func::FuncOp copy = cmpFn.clone();
   copy.setName(name);
   copy->setAttr(kThreadgroupPointersAttr, UnitAttr::get(rewriter.getContext()));
   gpuModule.getBody()->push_front(copy);
   return copy;
}

gpu::GPUFuncOp GpuRowSort::kernel(func::FuncOp callee, std::optional<unsigned> cmpPos, func::FuncOp cmp) {
   gpu::GPUModuleOp gpuModule = rewriter.getGPUModule();
   std::string name = "row_sort_" + callee.getName().str();
   if (cmp) name += "_" + cmp.getName().str();
   if (auto existing = gpuModule.lookupSymbol<gpu::GPUFuncOp>(name)) return existing;
   SmallVector<Type> argTypes;
   for (auto [i, t] : llvm::enumerate(callee.getFunctionType().getInputs())) {
      if (cmpPos != i) argTypes.push_back(t);
   }
   gpu::GPUFuncOp k;
   rewriter.atStartOf(gpuModule.getBody(), [&](SubOpRewriter& rewriter) {
      k = rewriter.create<gpu::GPUFuncOp>(loc, name, FunctionType::get(rewriter.getContext(), argTypes, {}));
   });
   k->setAttr(gpu::GPUDialect::getKernelFuncAttrName(), UnitAttr::get(rewriter.getContext()));
   OpBuilder b(rewriter.getContext());
   b.setInsertionPointToStart(&k.getBody().front());
   SmallVector<Value> args(k.getArguments().begin(), k.getArguments().end());
   if (cmpPos) args.insert(args.begin() + *cmpPos, b.create<func::ConstantOp>(loc, cmp.getFunctionType(), FlatSymbolRefAttr::get(rewriter.getContext(), cmp.getName())));
   b.create<func::CallOp>(loc, callee, args);
   b.create<gpu::ReturnOp>(loc);
   return k;
}

void GpuRowSort::launch(gpu::GPUFuncOp k, ValueRange args) {
   Value autoSize = rewriter.create<arith::ConstantIndexOp>(loc, -1);
   Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
   const gpu::KernelDim3 dims{.x = autoSize, .y = one, .z = one};
   Value token = rewriter.create<UnrealizedConversionCastOp>(loc, gpu::AsyncTokenType::get(rewriter.getContext()), stream).getResult(0);
   rewriter.launchGPUKernelAndWait(loc, k, k.getName(), dims, dims, 0, args, token);
}

void GpuRowSort::sortTiles(Value rows, Value n) {
   func::FuncOp decl = deviceFns(rewriter).sortTiles(cmpFn.getFunctionType());
   decl.setArgAttr(3, kThreadgroupPointersAttr, UnitAttr::get(rewriter.getContext()));
   launch(kernel(decl, 3, threadgroupComparator()), {rows, n, typeSize});
}

void GpuRowSort::sortGatherTiles(Value gather, Value rows) {
   func::FuncOp decl = deviceFns(rewriter).HeapSortTiles(cmpFn.getFunctionType());
   decl.setArgAttr(2, kThreadgroupPointersAttr, UnitAttr::get(rewriter.getContext()));
   launch(kernel(decl, 2, threadgroupComparator()), {gather, rows});
}

Value GpuRowSort::tileRows() {
   Value tileBytes = rewriter.create<arith::ConstantIntOp>(loc, kGpuSortTileBytes - 8, 32);
   Value perRow = rewriter.create<arith::AddIOp>(loc, typeSize, rewriter.create<arith::ConstantIntOp>(loc, 2 * sizeof(int32_t), 32));
   Value one = rewriter.create<arith::ConstantIntOp>(loc, 1, 32);
   return rewriter.create<arith::MaxSIOp>(loc, rewriter.create<arith::DivSIOp>(loc, tileBytes, perRow), one);
}

Value GpuRowSort::numMergeLevels(Value n) {
   Value zero = rewriter.create<arith::ConstantIntOp>(loc, 0, 32);
   auto loop = rewriter.create<scf::WhileOp>(loc, TypeRange{rewriter.getI32Type(), rewriter.getI32Type()}, ValueRange{tileRows(), zero});
   Block* before = new Block;
   Block* after = new Block;
   loop.getBefore().push_back(before);
   loop.getAfter().push_back(after);
   for (Block* b : {before, after}) {
      b->addArgument(rewriter.getI32Type(), loc);
      b->addArgument(rewriter.getI32Type(), loc);
   }
   rewriter.atStartOf(before, [&](SubOpRewriter& rewriter) {
      Value more = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, before->getArgument(0), n);
      rewriter.create<scf::ConditionOp>(loc, more, before->getArguments());
   });
   rewriter.atStartOf(after, [&](SubOpRewriter& rewriter) {
      Value nextW = rewriter.create<arith::MulIOp>(loc, after->getArgument(0), rewriter.create<arith::ConstantIntOp>(loc, 2, 32));
      Value levels = rewriter.create<arith::AddIOp>(loc, after->getArgument(1), rewriter.create<arith::ConstantIntOp>(loc, 1, 32));
      rewriter.create<scf::YieldOp>(loc, ValueRange{nextW, levels});
   });
   return loop.getResult(1);
}

Value GpuRowSort::mergeLevels(Value rows, Value spare, Value n) {
   gpu::GPUFuncOp merge = kernel(deviceFns(rewriter).sortMergeRows(cmpFn.getFunctionType()), 5, cmpFn);

   Value inRows = rewriter.create<arith::ConstantIntOp>(loc, 1, 1);
   auto loop = rewriter.create<scf::WhileOp>(loc, TypeRange{rewriter.getI32Type(), rewriter.getI1Type()}, ValueRange{tileRows(), inRows});
   Block* before = new Block;
   Block* after = new Block;
   loop.getBefore().push_back(before);
   loop.getAfter().push_back(after);
   for (Block* b : {before, after}) {
      b->addArgument(rewriter.getI32Type(), loc);
      b->addArgument(rewriter.getI1Type(), loc);
   }
   rewriter.atStartOf(before, [&](SubOpRewriter& rewriter) {
      Value more = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, before->getArgument(0), n);
      rewriter.create<scf::ConditionOp>(loc, more, before->getArguments());
   });
   rewriter.atStartOf(after, [&](SubOpRewriter& rewriter) {
      Value w = after->getArgument(0);
      Value srcIsRows = after->getArgument(1);
      Value src = rewriter.create<arith::SelectOp>(loc, srcIsRows, rows, spare);
      Value dst = rewriter.create<arith::SelectOp>(loc, srcIsRows, spare, rows);
      launch(merge, {src, dst, n, typeSize, w});
      Value nextW = rewriter.create<arith::MulIOp>(loc, w, rewriter.create<arith::ConstantIntOp>(loc, 2, 32));
      Value flipped = rewriter.create<arith::XOrIOp>(loc, srcIsRows, rewriter.create<arith::ConstantIntOp>(loc, 1, 1));
      rewriter.create<scf::YieldOp>(loc, ValueRange{nextW, flipped});
   });
   return rewriter.create<arith::SelectOp>(loc, loop.getResult(1), rows, spare);
}

Value GpuRowSort::sortRows(Value rows, Value spare, Value n) {
   sortTiles(rows, n);
   return mergeLevels(rows, spare, n);
}

Value GpuRowSort::sortGather(Value gather) {
   Value countPtr = rewriter.create<util::ArrayElementPtrOp>(loc, rewriter.getI8PtrType(), gather, rewriter.create<arith::ConstantIndexOp>(loc, gpuTopKGatherCountOffset));
   Value n = rewriter.readI32FromDevice(loc, countPtr);
   Value bytes = rewriter.create<arith::MulIOp>(loc, rewriter.create<arith::IndexCastUIOp>(loc, rewriter.getIndexType(), n),
                                                rewriter.create<arith::IndexCastUIOp>(loc, rewriter.getIndexType(), typeSize));
   Value rows = rt::DeviceMemoryFuncs::getPtrForArray(rewriter, loc)({bytes})[0];
   Value spare = rt::DeviceMemoryFuncs::getPtrForArray(rewriter, loc)({bytes})[0];
   sortGatherTiles(gather, rows);
   return mergeLevels(rows, spare, n);
}

} // namespace lingodb::compiler::subop_to_cf
