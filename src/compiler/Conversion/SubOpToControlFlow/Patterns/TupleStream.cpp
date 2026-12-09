// Generic tuple-stream and control-flow ops (map, filter, rename, nested map, loops,
// nested execution groups) plus the catch-all gather/scatter lowerings.
#include "../Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

class UnrealizedConversionCastLowering : public SubOpConversionPattern<mlir::UnrealizedConversionCastOp> {
   using SubOpConversionPattern<mlir::UnrealizedConversionCastOp>::SubOpConversionPattern;
   LogicalResult matchAndRewrite(mlir::UnrealizedConversionCastOp op, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      SmallVector<Type> convertedTypes;
      if (succeeded(typeConverter->convertTypes(op.getOutputs().getTypes(),
                                                convertedTypes)) &&
          convertedTypes == adaptor.getInputs().getTypes()) {
         rewriter.replaceOp(op, adaptor.getInputs());
         for (auto z : llvm::zip(op.getOutputs(), adaptor.getInputs())) {
            auto [output, input] = z;
            output.replaceUsesWithIf(input, [&](auto& use) -> bool {
               bool res = !(use.getOwner()->getDialect()->getNamespace() == "subop" || mlir::isa<mlir::UnrealizedConversionCastOp>(use.getOwner()));
               return res;
            });
         }
         return success();
      }
      convertedTypes.clear();
      if (succeeded(typeConverter->convertTypes(adaptor.getInputs().getTypes(),
                                                convertedTypes)) &&
          convertedTypes == op.getOutputs().getType()) {
         rewriter.replaceOp(op, adaptor.getInputs());
         for (auto z : llvm::zip(op.getOutputs(), op.getInputs())) {
            auto [output, input] = z;
            output.replaceUsesWithIf(input, [&](auto& use) -> bool {
               bool res = !(use.getOwner()->getDialect()->getNamespace() == "subop" || mlir::isa<mlir::UnrealizedConversionCastOp>(use.getOwner()));
               return res;
            });
         }
         return success();
      }
      convertedTypes.clear();
      if (succeeded(typeConverter->convertTypes(op.getOutputs().getTypes(), convertedTypes))) {
         auto newOp = rewriter.create<mlir::UnrealizedConversionCastOp>(op->getLoc(), convertedTypes, adaptor.getInputs());
         for (auto z : llvm::zip(op.getOutputs(), newOp.getOutputs())) {
            auto [output, newOutput] = z;
            output.replaceUsesWithIf(newOutput, [&](auto& use) -> bool {
               bool res = !(use.getOwner()->getDialect()->getNamespace() == "subop" || mlir::isa<mlir::UnrealizedConversionCastOp>(use.getOwner()));
               return res;
            });
            rewriter.replaceOp(op, newOp.getOutputs());
         }
         return success();
      }
      return failure();
   }
};

class GenerateLowering : public SubOpConversionPattern<subop::GenerateOp> {
   public:
   using SubOpConversionPattern<subop::GenerateOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::GenerateOp generateOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      ColumnMapping mapping;
      llvm::SmallVector<subop::GenerateEmitOp> emitOps;
      generateOp.getRegion().walk([&](subop::GenerateEmitOp emitOp) {
         emitOps.push_back(emitOp);
      });
      llvm::SmallVector<mlir::Value> streams;
      for (auto emitOp : emitOps) {
         mlir::OpBuilder::InsertionGuard guard(rewriter);
         rewriter.setInsertionPointAfter(emitOp);
         ColumnMapping mapping;
         mapping.define(generateOp.getGeneratedColumns(), emitOp.getValues());
         mlir::Value newInFlight = rewriter.createInFlight(mapping);
         streams.push_back(newInFlight);
         rewriter.eraseOp(emitOp);
      }

      rewriter.inlineBlock<tuples::ReturnOpAdaptor>(&generateOp.getRegion().front(), {}, [](auto x) {});
      for (auto [inflight, stream] : llvm::zip(streams, generateOp.getStreams())) {
         stream.replaceAllUsesWith(inflight);
      }
      rewriter.eraseOp(generateOp);

      return success();
   }
};

class MapLowering : public SubOpTupleStreamConsumerConversionPattern<subop::MapOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::MapOp>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::MapOp mapOp) const override {
      return success();
   }

   void rewrite(subop::MapOp mapOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto args = mapping.resolve(mapOp, mapOp.getInputCols());
      llvm::SmallVector<Value> res;

      rewriter.inlineBlock<tuples::ReturnOpAdaptor>(&mapOp.getFn().front(), args, [&](tuples::ReturnOpAdaptor adaptor) {
         res.insert(res.end(), adaptor.getResults().begin(), adaptor.getResults().end());
      });
      for (auto& r : res) {
         r = rewriter.getMapped(r);
      }
      mapping.define(mapOp.getComputedCols(), res);

      rewriter.replaceTupleStream(mapOp, mapping);
   }
};

class CombineTupleWithValuesLowering : public SubOpTupleStreamConsumerConversionPattern<subop::CombineTupleWithValues> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::CombineTupleWithValues>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::CombineTupleWithValues combineOp) const override {
      return success();
   }

   void rewrite(subop::CombineTupleWithValues combineOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      std::vector<mlir::Value> values(combineOp.getValues().begin(), combineOp.getValues().end());
      for (auto& v : values) {
         v = rewriter.getMapped(v);
      }
      mapping.define(combineOp.getColumns(), values);
      rewriter.replaceTupleStream(combineOp, mapping);
   }
};

class InFlightLowering : public SubOpConversionPattern<subop::InFlightOp> {
   public:
   using SubOpConversionPattern<subop::InFlightOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::InFlightOp inFlightOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      ColumnMapping mapping(inFlightOp);
      rewriter.replaceTupleStream(inFlightOp, mapping);
      return success();
   }
};

class FilterLowering : public SubOpTupleStreamConsumerConversionPattern<subop::FilterOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::FilterOp>::SubOpTupleStreamConsumerConversionPattern;
   LogicalResult match(subop::FilterOp filterOp) const override {
      return success();
   }

   void rewrite(subop::FilterOp filterOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto providedVals = mapping.resolve(filterOp, filterOp.getConditions());
      mlir::Value cond;
      if (providedVals.size() == 1) {
         cond = providedVals[0];
      } else {
         cond = rewriter.create<db::AndOp>(filterOp.getLoc(), providedVals);
      }
      if (!cond.getType().isInteger(1)) {
         cond = rewriter.create<db::DeriveTruth>(filterOp.getLoc(), cond);
      }
      if (filterOp.getFilterSemantic() == subop::FilterSemantic::none_true) {
         cond = rewriter.create<db::NotOp>(filterOp->getLoc(), cond);
      }
      auto ifOp = rewriter.create<mlir::scf::IfOp>(filterOp->getLoc(), mlir::TypeRange{}, cond);
      ifOp.ensureTerminator(ifOp.getThenRegion(), rewriter, filterOp->getLoc());
      rewriter.atStartOf(ifOp.thenBlock(), [&](SubOpRewriter& rewriter) {
         rewriter.replaceTupleStream(filterOp, mapping);
      });
   }
};

// Bloom-only emptiness check (no prior lookup): hash the probe keys, test the state's 2 bloom bits, and
// drop the tuple on a bloom-negative (key definitely absent): the OA lookup's prefilter
// (buildOABloomTest) on its own. A disabled bloom passes every tuple.
class FilterEmptyListLowering : public SubOpTupleStreamConsumerConversionPattern<subop::FilterEmptyListOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::FilterEmptyListOp>::SubOpTupleStreamConsumerConversionPattern;
   LogicalResult match(subop::FilterEmptyListOp op) const override {
      return mlir::isa<subop::OAMultiMapType>(op.getState().getType()) ? success() : failure();
   }
   void rewrite(subop::FilterEmptyListOp op, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto loc = op->getLoc();
      auto keyValues = mapping.resolve(op, op.getKeys());
      mlir::Value view = castToOAMultiMapView(rewriter, loc, adaptor.getState());
      mlir::Value hashIdx = hashKeys(keyValues, rewriter, loc);
      mlir::Value bloomPass = buildOABloomTest(rewriter, loc, view, hashIdx);
      auto ifOp = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{}, bloomPass);
      ifOp.ensureTerminator(ifOp.getThenRegion(), rewriter, loc);
      rewriter.atStartOf(ifOp.thenBlock(), [&](SubOpRewriter& rewriter) {
         rewriter.replaceTupleStream(op, mapping);
      });
   }
};

class RenameLowering : public SubOpTupleStreamConsumerConversionPattern<subop::RenamingOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::RenamingOp>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::RenamingOp renamingOp) const override {
      return success();
   }

   void rewrite(subop::RenamingOp renamingOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      for (mlir::Attribute attr : renamingOp.getColumns()) {
         auto relationDefAttr = mlir::dyn_cast_or_null<tuples::ColumnDefAttr>(attr);
         mlir::Attribute from = mlir::dyn_cast_or_null<mlir::ArrayAttr>(relationDefAttr.getFromExisting())[0];
         auto relationRefAttr = mlir::dyn_cast_or_null<tuples::ColumnRefAttr>(from);
         mapping.define(relationDefAttr, mapping.resolve(renamingOp, relationRefAttr));
      }
      rewriter.replaceTupleStream(renamingOp, mapping);
   }
};

class DefaultGatherOpLowering : public SubOpTupleStreamConsumerConversionPattern<subop::GatherOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::GatherOp>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::GatherOp gatherOp) const override {
      return success();
   }

   void rewrite(subop::GatherOp gatherOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto referenceType = mlir::cast<subop::StateEntryReference>(gatherOp.getRef().getColumn().type);
      EntryStorageHelper storageHelper(gatherOp, referenceType.getMembers(), referenceType.hasLock(), typeConverter);
      storageHelper.loadIntoColumns(gatherOp.getMapping(), mapping, mapping.resolve(gatherOp, gatherOp.getRef()), rewriter, gatherOp->getLoc());
      rewriter.replaceTupleStream(gatherOp, mapping);
   }
};

class ScatterOpLowering : public SubOpTupleStreamConsumerConversionPattern<subop::ScatterOp, 1> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::ScatterOp>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::ScatterOp scatterOp) const override {
      return success();
   }

   void rewrite(subop::ScatterOp scatterOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto referenceType = mlir::cast<subop::StateEntryReference>(scatterOp.getRef().getColumn().type);
      auto columns = referenceType.getMembers();
      EntryStorageHelper storageHelper(scatterOp, columns, referenceType.hasLock(), typeConverter);
      auto ref = mapping.resolve(scatterOp, scatterOp.getRef());
      auto values = storageHelper.getValueMap(ref, rewriter, scatterOp->getLoc());
      for (auto x : scatterOp.getMapping().getMapping()) {
         values.set(x.first, mapping.resolve(scatterOp, x.second));
      }
      values.store();
      rewriter.eraseOp(scatterOp);
   }
};

class NestedMapLowering : public SubOpTupleStreamConsumerConversionPattern<subop::NestedMapOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::NestedMapOp>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::NestedMapOp nestedMapOp) const override {
      auto nestedExecutionGroup = mlir::dyn_cast_or_null<subop::NestedExecutionGroupOp>(&nestedMapOp.getRegion().front().front());
      if (!nestedExecutionGroup) {
         nestedMapOp.emitError("NestedMapOp should have a NestedExecutionGroupOp as the first operation in the region");
         return failure();
      }
      auto returnOp = mlir::cast<tuples::ReturnOp>(nestedMapOp.getRegion().front().getTerminator());
      if (!returnOp.getResults().empty()) {
         nestedMapOp.emitError("NestedMapOp should not return any values for the lowering");
         return failure();
      }
      return success();
   }

   void rewrite(subop::NestedMapOp nestedMapOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      for (auto [p, a] : llvm::zip(nestedMapOp.getParameters(), nestedMapOp.getRegion().front().getArguments().drop_front())) {
         rewriter.map(a, mapping.resolve(nestedMapOp, mlir::cast<tuples::ColumnRefAttr>(p)));
      }
      auto nestedExecutionGroup = mlir::cast<subop::NestedExecutionGroupOp>(&nestedMapOp.getRegion().front().front());

      mlir::IRMapping outerMapping;
      for (auto [i, b] : llvm::zip(nestedExecutionGroup.getInputs(), nestedExecutionGroup.getRegion().front().getArguments())) {
         outerMapping.map(b, rewriter.getMapped(i));
      }
      const bool wasInNestedMapBody = rewriter.inNestedMapBody;
      rewriter.inNestedMapBody = true;
      for (auto& op : nestedExecutionGroup.getRegion().front().getOperations()) {
         if (auto step = mlir::dyn_cast_or_null<subop::ExecutionStepOp>(&op)) {
            auto guard = rewriter.nest(outerMapping, step);
            for (auto [param, arg, isThreadLocal] : llvm::zip(step.getInputs(), step.getSubOps().front().getArguments(), step.getIsThreadLocal())) {
               mlir::Value input = outerMapping.lookup(param);
               rewriter.map(arg, input);
            }
            llvm::SmallVector<mlir::Operation*> ops;
            auto returnOp = mlir::cast<subop::ExecutionStepReturnOp>(step.getSubOps().front().getTerminator());
            for (auto& op : step.getSubOps().front()) {
               if (&op == returnOp)
                  break;
               ops.push_back(&op);
            }
            for (auto* op : ops) {
               op->remove();
               rewriter.insertAndRewrite(op);
            }
            for (auto [i, o] : llvm::zip(returnOp.getInputs(), step.getResults())) {
               auto mapped = rewriter.getMapped(i);
               outerMapping.map(o, mapped);
            }
         }
      }
      rewriter.inNestedMapBody = wasInNestedMapBody;
      rewriter.eraseOp(nestedMapOp);
   }
};

namespace {
template <class T>
llvm::SmallVector<T> repeat(T val, size_t times) {
   llvm::SmallVector<T> res{};
   for (auto i = 0ul; i < times; i++) res.push_back(val);
   return res;
}
} // namespace

class LoopLowering : public SubOpConversionPattern<subop::LoopOp> {
   public:
   using SubOpConversionPattern<subop::LoopOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::LoopOp loopOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto loc = loopOp->getLoc();
      auto* b = loopOp.getBody();
      auto* terminator = b->getTerminator();
      auto continueOp = mlir::cast<subop::LoopContinueOp>(terminator);
      mlir::Value trueValue = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, rewriter.getI1Type());
      llvm::SmallVector<mlir::Type> iterTypes;
      llvm::SmallVector<mlir::Value> iterArgs;

      iterTypes.push_back(rewriter.getI1Type());
      for (auto argumentType : loopOp.getBody()->getArgumentTypes()) {
         iterTypes.push_back(typeConverter->convertType(argumentType));
      }
      iterArgs.push_back(trueValue);
      iterArgs.insert(iterArgs.end(), adaptor.getArgs().begin(), adaptor.getArgs().end());
      auto whileOp = rewriter.create<mlir::scf::WhileOp>(loc, iterTypes, iterArgs);
      auto* before = new Block;
      before->addArguments(iterTypes, repeat(loc, iterTypes.size()));
      whileOp.getBefore().push_back(before);

      rewriter.atStartOf(before, [&](SubOpRewriter& rewriter) {
         rewriter.create<mlir::scf::ConditionOp>(loc, before->getArgument(0), before->getArguments());
      });

      auto nestedExecutionGroup = mlir::dyn_cast_or_null<subop::NestedExecutionGroupOp>(&loopOp.getBody()->front());
      if (!nestedExecutionGroup) {
         loopOp.emitError("LoopOp should have a NestedExecutionGroupOp as the first operation in the region");
         return failure();
      }
      auto* after = new Block;
      after->addArguments(iterTypes, repeat(loc, iterTypes.size()));
      whileOp.getAfter().push_back(after);
      rewriter.atStartOf(after, [&](SubOpRewriter& rewriter) {
         llvm::SmallVector<mlir::Value> args;
         for (size_t i = 0; i < loopOp.getBody()->getNumArguments(); i++) {
            mlir::Value whileArg = after->getArguments()[i + 1];
            rewriter.map(loopOp.getBody()->getArgument(i), whileArg);
         }
         mlir::IRMapping nestedGroupResultMapping;

         mlir::IRMapping outerMapping;
         for (auto [i, b] : llvm::zip(nestedExecutionGroup.getInputs(), nestedExecutionGroup.getRegion().front().getArguments())) {
            outerMapping.map(b, rewriter.getMapped(i));
         }
         for (auto& op : nestedExecutionGroup.getRegion().front().getOperations()) {
            if (auto step = mlir::dyn_cast_or_null<subop::ExecutionStepOp>(&op)) {
               auto guard = rewriter.nest(outerMapping, step);
               for (auto [param, arg, isThreadLocal] : llvm::zip(step.getInputs(), step.getSubOps().front().getArguments(), step.getIsThreadLocal())) {
                  mlir::Value input = outerMapping.lookup(param);
                  rewriter.map(arg, input);
               }
               llvm::SmallVector<mlir::Operation*> ops;
               for (auto& op : step.getSubOps().front()) {
                  if (&op == step.getSubOps().front().getTerminator())
                     break;
                  ops.push_back(&op);
               }
               for (auto* op : ops) {
                  rewriter.operator mlir::OpBuilder&().setInsertionPointToEnd(after);
                  op->remove();
                  rewriter.insertAndRewrite(op);
               }
               auto returnOp = mlir::cast<subop::ExecutionStepReturnOp>(step.getSubOps().front().getTerminator());
               for (auto [i, o] : llvm::zip(returnOp.getInputs(), step.getResults())) {
                  auto mapped = rewriter.getMapped(i);
                  outerMapping.map(o, mapped);
               }
            } else if (auto returnOp = mlir::dyn_cast_or_null<subop::NestedExecutionGroupReturnOp>(&op)) {
               for (auto [i, o] : llvm::zip(returnOp.getInputs(), nestedExecutionGroup.getResults())) {
                  nestedGroupResultMapping.map(o, outerMapping.lookup(i));
               }
            }
         }
         rewriter.operator mlir::OpBuilder&().setInsertionPointToEnd(after);
         llvm::SmallVector<mlir::Value> res;
         auto simpleStateType = mlir::cast<subop::SimpleStateType>(continueOp.getOperandTypes()[0]);
         EntryStorageHelper storageHelper(loopOp, simpleStateType.getMembers(), simpleStateType.hasLock(), typeConverter);
         auto shouldContinueBool = storageHelper.getValueMap(nestedGroupResultMapping.lookup(continueOp.getOperand(0)), rewriter, loc).get(continueOp.getCondMember().getMember());
         res.push_back(shouldContinueBool);
         for (auto operand : continueOp->getOperands().drop_front()) {
            res.push_back(nestedGroupResultMapping.lookup(operand));
         }
         rewriter.create<mlir::scf::YieldOp>(loc, res);
      });
      rewriter.replaceOp(loopOp, whileOp.getResults().drop_front());
      return success();
   }
};

class NestedExecutionGroupLowering : public SubOpConversionPattern<subop::NestedExecutionGroupOp> {
   public:
   using SubOpConversionPattern<subop::NestedExecutionGroupOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::NestedExecutionGroupOp nestedExecutionGroup, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto loc = nestedExecutionGroup->getLoc();
      auto dummyOp = rewriter.create<mlir::arith::ConstantIntOp>(loc, 0, rewriter.getI1Type());
      rewriter.operator mlir::OpBuilder&().setInsertionPoint(dummyOp);
      mlir::IRMapping nestedGroupResultMapping;

      mlir::IRMapping outerMapping;
      for (auto [i, b] : llvm::zip(adaptor.getInputs(), nestedExecutionGroup.getRegion().front().getArguments())) {
         outerMapping.map(b, i);
      }
      llvm::SmallVector<mlir::Value> toReplaceWith;
      for (auto& op : nestedExecutionGroup.getRegion().front().getOperations()) {
         if (auto step = mlir::dyn_cast_or_null<subop::ExecutionStepOp>(&op)) {
            auto guard = rewriter.nest(outerMapping, step);
            for (auto [param, arg, isThreadLocal] : llvm::zip(step.getInputs(), step.getSubOps().front().getArguments(), step.getIsThreadLocal())) {
               mlir::Value input = outerMapping.lookup(param);
               rewriter.map(arg, input);
            }
            llvm::SmallVector<mlir::Operation*> ops;
            for (auto& op : step.getSubOps().front()) {
               if (&op == step.getSubOps().front().getTerminator())
                  break;
               ops.push_back(&op);
            }
            for (auto* op : ops) {
               rewriter.operator mlir::OpBuilder&().setInsertionPoint(dummyOp);
               op->remove();
               rewriter.insertAndRewrite(op);
            }
            auto returnOp = mlir::cast<subop::ExecutionStepReturnOp>(step.getSubOps().front().getTerminator());
            for (auto [i, o] : llvm::zip(returnOp.getInputs(), step.getResults())) {
               auto mapped = rewriter.getMapped(i);
               outerMapping.map(o, mapped);
            }
         } else if (auto returnOp = mlir::dyn_cast_or_null<subop::NestedExecutionGroupReturnOp>(&op)) {
            for (auto [i, o] : llvm::zip(returnOp.getInputs(), nestedExecutionGroup.getResults())) {
               toReplaceWith.push_back(outerMapping.lookup(i));
            }
         }
      }
      rewriter.replaceOp(nestedExecutionGroup, toReplaceWith);
      return success();
   }
};

class SetTrackedCountLowering : public SubOpConversionPattern<subop::SetTrackedCountOp> {
   public:
   using SubOpConversionPattern<subop::SetTrackedCountOp>::SubOpConversionPattern;
   LogicalResult matchAndRewrite(subop::SetTrackedCountOp setTrackedCountOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto loc = setTrackedCountOp->getLoc();
      // Get resultId
      mlir::Value resultId = rewriter.create<mlir::arith::ConstantIntOp>(loc, setTrackedCountOp.getResultId(), mlir::IntegerType::get(rewriter.getContext(), 32));

      // Get tupleCount
      Value loadedTuple = rewriter.create<util::LoadOp>(loc, adaptor.getTupleCount());
      Value tupleCount = rewriter.create<util::UnPackOp>(loc, loadedTuple).getResults()[0];

      rt::ExecutionContext::setTupleCount(rewriter, loc)({resultId, tupleCount});
      rewriter.eraseOp(setTrackedCountOp);
      return mlir::success();
   }
};

void populateTupleStreamPatternsCPU(PatternRegistrar& patterns) {
   patterns.add<MapLowering>();
   patterns.add<FilterLowering>();
   patterns.add<FilterEmptyListLowering>();
   patterns.add<RenameLowering>();
   patterns.add<DefaultGatherOpLowering>();
   patterns.add<ScatterOpLowering>();
   patterns.add<NestedMapLowering>();
   patterns.add<UnrealizedConversionCastLowering>();
   patterns.add<InFlightLowering>();
   patterns.add<CombineTupleWithValuesLowering>();
   patterns.add<GenerateLowering>();
   patterns.add<LoopLowering>();
   patterns.add<NestedExecutionGroupLowering>();
   patterns.add<SetTrackedCountLowering>();
}
void populateTupleStreamPatternsGPU(PatternRegistrar& patterns) {
   patterns.add<MapLowering>();
   patterns.add<FilterLowering>();
   patterns.add<FilterEmptyListLowering>();
   patterns.add<RenameLowering>();
   patterns.add<DefaultGatherOpLowering>();
   patterns.add<ScatterOpLowering>();
   patterns.add<NestedMapLowering>();
   patterns.add<UnrealizedConversionCastLowering>();
   patterns.add<InFlightLowering>();
   patterns.add<CombineTupleWithValuesLowering>();
   patterns.add<GenerateLowering>();
   patterns.add<LoopLowering>();
   patterns.add<NestedExecutionGroupLowering>();
}

} // namespace lingodb::compiler::subop_to_cf
