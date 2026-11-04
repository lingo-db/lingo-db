// External (persistent) hash indices: get, lookup, list scan, gather.
#include "../Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

class ScanExternalHashIndexListLowering : public SubOpConversionPattern<subop::ScanListOp> {
   public:
   using SubOpConversionPattern<subop::ScanListOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::ScanListOp scanOp, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      auto listType = mlir::dyn_cast_or_null<subop::ListType>(scanOp.getList().getType());
      if (!listType) return mlir::failure();

      subop::ExternalHashIndexType externalHashIndexType;
      if (auto lookupRefType = mlir::dyn_cast_or_null<subop::LookupEntryRefType>(listType.getT())) {
         if (!(externalHashIndexType = mlir::dyn_cast_or_null<subop::ExternalHashIndexType>(lookupRefType.getState()))) {
            return mlir::failure();
         };
      } else if (auto entryRefType = mlir::dyn_cast_or_null<subop::ExternalHashIndexEntryRefType>(listType.getT())) {
         externalHashIndexType = entryRefType.getExternalHashIndex();
      } else {
         return mlir::failure();
      }

      auto loc = scanOp->getLoc();
      auto* ctxt = rewriter.getContext();

      // Get correct types
      auto tupleType = mlir::TupleType::get(ctxt, unpackTypes(externalHashIndexType.getMembers()));
      mlir::TypeRange typeRange{tupleType.getTypes()};
      auto i16T = mlir::IntegerType::get(rewriter.getContext(), 16);
      auto i32T = mlir::IntegerType::get(rewriter.getContext(), 32);
      auto recordBatchInfoRepr = mlir::TupleType::get(ctxt, {i32T, i32T, util::RefType::get(i16T), util::RefType::get(arrow::ArrayType::get(ctxt))});

      // Create while loop to extract all chained values from hash table
      auto whileOp = rewriter.create<mlir::scf::WhileOp>(loc, mlir::TypeRange{}, mlir::ValueRange{});
      Block* conditionBlock = new Block;
      Block* bodyBlock = new Block;
      whileOp.getBefore().push_back(conditionBlock);
      whileOp.getAfter().push_back(bodyBlock);

      ColumnMapping mapping;

      // Check if iterator contains another value
      rewriter.atStartOf(conditionBlock, [&](SubOpRewriter& rewriter) {
         mlir::Value cont = rt::HashIndexIteration::hasNext(rewriter, loc)({adaptor.getList()})[0];
         rewriter.create<scf::ConditionOp>(loc, cont, mlir::ValueRange{});
      });

      // Load record batch from iterator
      rewriter.atStartOf(bodyBlock, [&](SubOpRewriter& rewriter) {
         mlir::Value list = adaptor.getList();
         mlir::Value recordBatchPointer;
         rewriter.atStartOf(&scanOp->getParentOfType<mlir::func::FuncOp>().getBody().front(), [&](SubOpRewriter& rewriter) {
            recordBatchPointer = rewriter.create<util::AllocaOp>(loc, util::RefType::get(rewriter.getContext(), recordBatchInfoRepr), mlir::Value());
         });
         rt::HashIndexIteration::consumeRecordBatch(rewriter, loc)({list, recordBatchPointer});
         mlir::Value ptrToColumns = rewriter.create<util::LoadElementOp>(loc, util::RefType::get(arrow::ArrayType::get(ctxt)), recordBatchPointer, 3);
         llvm::SmallVector<mlir::Value> arrays;
         for (size_t i = 0; i < externalHashIndexType.getMembers().getMembers().size(); i++) {
            auto ci = rewriter.create<mlir::arith::ConstantIndexOp>(loc, i);
            auto array = rewriter.create<util::LoadOp>(loc, ptrToColumns, ci);
            arrays.push_back(array);
         }
         auto arraysVal = rewriter.create<util::PackOp>(loc, arrays);
         auto start = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 0);
         mlir::Value globalOffset = rewriter.create<util::LoadElementOp>(loc, i32T, recordBatchPointer, 1);
         globalOffset = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), globalOffset);
         mlir::Value end = rewriter.create<util::LoadElementOp>(loc, i32T, recordBatchPointer, 0);
         end = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), end);
         auto c1 = rewriter.create<mlir::arith::ConstantIndexOp>(loc, 1);
         auto forOp2 = rewriter.create<mlir::scf::ForOp>(loc, start, end, c1, mlir::ValueRange{});
         rewriter.atStartOf(forOp2.getBody(), [&](SubOpRewriter& rewriter) {
            auto withOffset = rewriter.create<mlir::arith::AddIOp>(loc, forOp2.getInductionVar(), globalOffset);
            auto currentRecord = rewriter.create<util::PackOp>(loc, mlir::ValueRange{withOffset, arraysVal});
            mapping.define(scanOp.getElem(), currentRecord);
            rewriter.replaceTupleStream(scanOp, mapping);
         });
         rewriter.create<mlir::scf::YieldOp>(loc);
      });

      return success();
   }
};

class LookupExternalHashIndexLowering : public SubOpTupleStreamConsumerConversionPattern<subop::LookupOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::LookupOp>::SubOpTupleStreamConsumerConversionPattern;
   LogicalResult match(subop::LookupOp lookupOp) const override {
      if (!mlir::isa<subop::ExternalHashIndexType>(lookupOp.getState().getType())) return failure();
      return success();
   }

   void rewrite(subop::LookupOp lookupOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto loc = lookupOp->getLoc();

      // Calculate hash value and perform lookup in external index hashmap
      auto hashValue = rewriter.create<db::Hash>(loc, mapping.resolve(lookupOp, lookupOp.getKeys()));
      mlir::Value list = rt::HashIndexAccess::lookup(rewriter, loc)({adaptor.getState(), hashValue})[0];

      mapping.define(lookupOp.getRef(), list);
      rewriter.replaceTupleStream(lookupOp, mapping);
   }
};

class ExternalHashIndexRefGatherOpLowering : public SubOpTupleStreamConsumerConversionPattern<subop::GatherOp, 2> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::GatherOp, 2>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::GatherOp gatherOp) const override {
      auto refType = gatherOp.getRef().getColumn().type;
      if (!mlir::isa<subop::ExternalHashIndexEntryRefType>(refType)) { return failure(); }
      return success();
   }

   void rewrite(subop::GatherOp gatherOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto refType = gatherOp.getRef().getColumn().type;
      auto columns = mlir::cast<subop::ExternalHashIndexEntryRefType>(refType).getMembers();
      auto tableRefVal = mapping.resolve(gatherOp, gatherOp.getRef());
      llvm::SmallVector<mlir::Value> unPacked;
      rewriter.createOrFold<util::UnPackOp>(unPacked, gatherOp->getLoc(), tableRefVal);
      auto currRow = unPacked[0];
      llvm::SmallVector<mlir::Value> unPackedColumns;
      rewriter.createOrFold<util::UnPackOp>(unPackedColumns, gatherOp->getLoc(), unPacked[1]);
      auto members = columns.getMembers();
      for (size_t i = 0; i < members.size(); i++) {
         auto member = members[i];
         if (gatherOp.getMapping().hasMember(member)) {
            auto columnDefAttr = gatherOp.getMapping().getColumnDef(member);
            auto colArray = unPackedColumns[i];
            auto type = columnDefAttr.getColumn().type;
            //todo: use MLIR interfaces to get the "right" operation for loading a certain type from an arrow array?
            mlir::Value loaded = rewriter.create<db::LoadArrowOp>(gatherOp->getLoc(), type, colArray, currRow);
            mapping.define(columnDefAttr, loaded);
         }
      }
      rewriter.replaceTupleStream(gatherOp, mapping);
   }
};

class GetExternalHashIndexLowering : public SubOpConversionPattern<subop::GetExternalOp> {
   public:
   using SubOpConversionPattern<subop::GetExternalOp>::SubOpConversionPattern;

   LogicalResult matchAndRewrite(subop::GetExternalOp op, OpAdaptor adaptor, SubOpRewriter& rewriter) const override {
      if (!mlir::isa<subop::ExternalHashIndexType>(op.getType())) return failure();
      mlir::Value description = rewriter.create<util::CreateConstVarLen>(op->getLoc(), util::VarLen32Type::get(rewriter.getContext()), op.getDescrAttr());

      rewriter.replaceOp(op, rt::RelationHelper::accessHashIndex(rewriter, op->getLoc())({description})[0]);
      return mlir::success();
   }
};

void populateExternalHashIndexPatternsCPU(PatternRegistrar& patterns) {
   patterns.add<GetExternalHashIndexLowering>();
   patterns.add<ScanExternalHashIndexListLowering>();
   patterns.add<LookupExternalHashIndexLowering>();
   patterns.add<ExternalHashIndexRefGatherOpLowering>();
}
void populateExternalHashIndexPatternsGPU(PatternRegistrar& patterns) {
   patterns.add<GetExternalHashIndexLowering>();
   patterns.add<ScanExternalHashIndexListLowering>();
   patterns.add<LookupExternalHashIndexLowering>();
   patterns.add<ExternalHashIndexRefGatherOpLowering>();
}

} // namespace lingodb::compiler::subop_to_cf
