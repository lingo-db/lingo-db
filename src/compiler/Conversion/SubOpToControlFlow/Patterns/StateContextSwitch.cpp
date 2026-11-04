// subop.state_context_switch: moving a state between host and device memory, for every state type
// a GPU plan moves (simple states, buffers, pre-aggregation fragments and tables, result tables,
// TopK heaps). The op sits in a CPU step, between the steps that use the state on either side.
#include "../Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

class StateContextSwitchLowering : public SubOpConversionPattern<subop::StateContextSwitchOp> {
   public:
   using SubOpConversionPattern<subop::StateContextSwitchOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::StateContextSwitchOp op, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto loc = op->getLoc();
      mlir::Value resultRef;
      mlir::Value typeSize;
      if (mlir::isa<subop::SimpleStateType>(op.getType())) {
         typeSize = rewriter.create<util::SizeOfOp>(op->getLoc(), rewriter.getIndexType(), mlir::cast<util::RefType>(typeConverter->convertType(op.getType())).getElementType());
      } else if (mlir::isa<subop::PreAggrHtFragmentType>(op.getType())) {
         typeSize = rewriter.create<mlir::arith::ConstantIndexOp>(op->getLoc(), gpuPreAggrFragmentSize);
      } else if (mlir::isa<subop::BufferType>(op.getType())) {
         typeSize = rewriter.create<mlir::arith::ConstantIndexOp>(op->getLoc(), gpuGrowingBufferSize);
      } else if (mlir::isa<subop::PreAggrHtType>(op.getType())) {
         typeSize = rewriter.create<mlir::arith::ConstantIndexOp>(op->getLoc(), gpuPreAggrHtSize);
      } else if (auto resultTableType = mlir::dyn_cast<subop::ResultTableType>(op.getType())) {
         auto numCols = resultTableType.getMembers().getMembers().size();
         if (kGpuRowIndexedResultTable) {
            typeSize = rewriter.create<mlir::arith::ConstantIndexOp>(op->getLoc(), gpuResultTableSize(numCols));
         } else {
            typeSize = rewriter.create<mlir::arith::ConstantIndexOp>(op->getLoc(), gpuResultBuildersHeaderSize + numCols * gpuColumnBuilderSize);
         }
      } else {
         assert(0 && "Unknown/unsupported state type");
      }
      if (op.getDirectionAttr().getValue() == subop::DataMovementDirection::fromDevice) {
         resultRef = rewriter.create<util::AllocaOp>(op->getLoc(), rewriter.getI8PtrType(), typeSize);
         rt::DeviceMemoryFuncs::threadCopyFromGPUSync(rewriter, op->getLoc())({resultRef, adaptor.getInput(), typeSize});
      } else { // toDevice
         // A lock will come directly after the state: all states that go to GPU are lockable, represented as {bytes_for_state,bytes_for_lock}.
         mlir::Value lockSize = rewriter.create<util::SizeOfOp>(op->getLoc(), rewriter.getIndexType(), rewriter.getI64Type());
         // Prepare a lock (set to 0)
         mlir::Value lockCPURef = rewriter.create<util::AllocaOp>(op->getLoc(), util::RefType::get(rewriter.getI64Type()), mlir::Value());
         mlir::Value lockInitVal = rewriter.create<mlir::arith::ConstantIntOp>(op->getLoc(), 0, rewriter.getI64Type());
         rewriter.create<util::StoreOp>(op->getLoc(), lockInitVal, lockCPURef, mlir::Value());
         mlir::Value lockableTypeSize = rewriter.create<mlir::arith::AddIOp>(op->getLoc(), typeSize, lockSize);
         // Allocate memory for state + lock
         resultRef = rt::DeviceMemoryFuncs::getPtrForArray(rewriter, op->getLoc())({lockableTypeSize})[0];
         // send type
         rt::DeviceMemoryFuncs::threadSendToGPUSync(rewriter, op->getLoc())({adaptor.getInput(), resultRef, typeSize});
         // send it to a location right after the state
         mlir::Value lockOffsetDevicePtr = rewriter.create<util::ArrayElementPtrOp>(op->getLoc(), rewriter.getI8PtrType(), resultRef, typeSize);
         rt::DeviceMemoryFuncs::threadSendToGPUSync(rewriter, op->getLoc())({lockCPURef, lockOffsetDevicePtr, lockSize});
      }
      rewriter.replaceOp(op, resultRef);
      return mlir::success();
   }
};

void populateStateContextSwitchPatternsCPU(PatternRegistrar& patterns) {
   patterns.add<StateContextSwitchLowering>();
}

} // namespace lingodb::compiler::subop_to_cf
