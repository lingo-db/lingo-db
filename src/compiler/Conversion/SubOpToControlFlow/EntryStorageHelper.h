// Physical layout of state entries (member -> tuple slot, null-bit compression,
// per-entry lock) and the derived hash-table entry types.
#pragma once
#include "Common.h"

namespace lingodb::compiler::subop_to_cf {
class EntryStorageHelper {
   mlir::Operation* op;
   subop::StateMembersAttr members;
   mlir::TupleType storageType;
   size_t nullBitSetPos; //position of the nullBitSet in the entry
   mlir::Type nullBitsetType; //physical type of the nullBitSet (e.g. i8,i32, i64,...)
   bool withLock;

   struct MemberInfo {
      bool isNullable;
      size_t nullBitOffset;
      mlir::Type stored;
      size_t offset;
   };
   llvm::SmallDenseMap<Member, MemberInfo, 16> memberInfos;

   public:
   static bool compressionEnabled;
   // GPU lowering: per-entry locks are i32 words (see the constructor); the host lock is one byte.
   static bool gpuEntryLocks;
   EntryStorageHelper(mlir::Operation* op, subop::StateMembersAttr members, bool withLock, mlir::TypeConverter* typeConverter, llvm::SmallVector<mlir::Type> preTypes = {}) : op(op), members(members), withLock(withLock) {
      auto& memberManager = members.getContext()->getLoadedDialect<subop::SubOperatorDialect>()->getMemberManager();
      llvm::SmallVector<mlir::Type> types;
      types.insert(types.end(), preTypes.begin(), preTypes.end());
      size_t nullBitOffset = 0;
      for (auto m : members.getMembers()) {
         auto type = memberManager.getType(m);
         auto converted = typeConverter->convertType(type);
         type = converted ? converted : type;
         MemberInfo memberInfo;
         if (auto nullableType = mlir::dyn_cast_or_null<db::NullableType>(type)) {
            auto charType = mlir::dyn_cast_or_null<db::CharType>(nullableType.getType());
            if (mlir::isa<db::StringType>(nullableType.getType()) || (charType && charType.getLen() > 1)) {
               memberInfo.isNullable = false;
               memberInfo.stored = type;
            } else {
               // Compression is bounded
               if (compressionEnabled && nullBitOffset <= 63) {
                  memberInfo.isNullable = true;
                  if (nullBitOffset == 0) {
                     nullBitSetPos = types.size();
                     types.push_back(mlir::Type());
                  }
                  memberInfo.nullBitOffset = nullBitOffset++;
                  memberInfo.stored = nullableType.getType();
               } else {
                  memberInfo.isNullable = false;
                  memberInfo.stored = type;
               }
            }
         } else {
            memberInfo.isNullable = false;
            memberInfo.stored = type;
         }
         memberInfo.offset = types.size();
         memberInfos.insert({m, memberInfo});
         types.push_back(memberInfo.stored);
      }
      if (nullBitOffset == 0) {
      } else if (nullBitOffset <= 8) {
         nullBitsetType = mlir::IntegerType::get(members.getContext(), 8);
      } else if (nullBitOffset <= 16) {
         nullBitsetType = mlir::IntegerType::get(members.getContext(), 16);
      } else if (nullBitOffset <= 32) {
         nullBitsetType = mlir::IntegerType::get(members.getContext(), 32);
      } else if (nullBitOffset <= 64) {
         nullBitsetType = mlir::IntegerType::get(members.getContext(), 64);
      } else {
         assert(false && "should not happen");
      }
      if (nullBitOffset > 0) {
         types[nullBitSetPos] = nullBitsetType;
      }
      if (withLock) {
         // GPU: i32 (not i8): the per-entry lock is acquired with a 32-bit atomicCAS
         // (device acquireEntryLock), which requires a 4-byte aligned word. The host
         // EntryLock (std::atomic_flag, 1 byte) still fits inside this slot.
         auto lockType = mlir::IntegerType::get(members.getContext(), gpuEntryLocks ? 32 : 8);
         types.push_back(lockType);
      }
      storageType = mlir::TupleType::get(members.getContext(), types);
   }
   mlir::Value getPointer(mlir::Value ref, Member member, mlir::OpBuilder& rewriter, mlir::Location loc) {
      const auto& memberInfo = memberInfos.at(member);
      assert(!memberInfo.isNullable);
      return rewriter.create<util::TupleElementPtrOp>(loc, util::RefType::get(rewriter.getContext(), memberInfo.stored), ref, memberInfo.offset);
   }
   mlir::Value getLockPointer(mlir::Value ref, mlir::OpBuilder& rewriter, mlir::Location loc) {
      assert(withLock);
      assert(mlir::isa<mlir::IntegerType>(storageType.getTypes().back()));
      return rewriter.create<util::TupleElementPtrOp>(loc, util::RefType::get(rewriter.getContext(), storageType.getTypes().back()), ref, storageType.getTypes().size() - 1);
   }

   class LazyValueMap {
      llvm::SmallDenseMap<Member, mlir::Value> values;
      // name -> (isNull: i1) mapping
      llvm::SmallDenseMap<Member, mlir::Value> nullBitCache;
      std::optional<mlir::Value> nullBitSet;
      mlir::Value ref;
      bool refIsRefType = false;

      mlir::OpBuilder& rewriter;
      mlir::Location loc;
      const EntryStorageHelper& esh;
      llvm::SmallVector<Member> relevantMembers;

      public:
      LazyValueMap(mlir::Value ref, mlir::OpBuilder& rewriter, mlir::Location loc, const EntryStorageHelper& esh, std::optional<llvm::SmallVector<Member>> relevantMembers) : ref(ref), rewriter(rewriter), loc(loc), esh(esh) {
         if (!relevantMembers) {
            this->relevantMembers = esh.members.getMembers();
         } else {
            this->relevantMembers = *relevantMembers;
         }
      }
      void set(const Member& member, mlir::Value value) {
         values[member] = std::move(value);
      }
      mlir::Value& get(const Member& member) {
         assert(esh.memberInfos.contains(member) && "Member not found");
         return values[member] = loadValue(member);
      }

      void store() {
         ensureRefIsRefType();
         if (esh.nullBitsetType) {
            if (values.size() < esh.memberInfos.size()) {
               // load null bit set if not already loaded (not loaded if only set() was called on the map)
               // null bit set not required if all members are loaded
               populateNullBitSet();
            } else if (!nullBitSet) {
               nullBitSet = rewriter.create<mlir::arith::ConstantIntOp>(loc, 0, esh.nullBitsetType);
            }
         }
         for (auto& [name, value] : values) {
            const MemberInfo& memberInfo = esh.memberInfos.at(name);
            if (memberInfo.isNullable) {
               llvm::SmallVector<mlir::Value> isNullVals;
               rewriter.createOrFold<db::IsNullOp>(isNullVals, loc, value);
               const mlir::Value nullBit = isNullVals[0];
               nullBitSet = rewriter.create<util::SetBitConstOp>(loc, esh.nullBitsetType, *nullBitSet, nullBit, memberInfo.nullBitOffset);
               llvm::SmallVector<mlir::Value> rawValues;
               rewriter.createOrFold<db::NullableGetVal>(rawValues, loc, value);
               value = rawValues[0];
            }
            // now, actually store the value (not just whether it's null)
            rewriter.create<util::StoreElementOp>(loc, value, ref, memberInfo.offset);
         }
         if (esh.nullBitsetType) {
            rewriter.create<util::StoreElementOp>(loc, *nullBitSet, ref, esh.nullBitSetPos);
         }
      }

      struct Iterator {
         LazyValueMap* lvm;
         size_t index;

         using iterator_category = std::input_iterator_tag;
         using value_type = mlir::Value;
         using difference_type = std::ptrdiff_t;
         using pointer = mlir::Value*;
         using reference = mlir::Value&;

         Iterator& operator++() {
            ++index;
            return *this;
         }

         Iterator operator++(int) {
            Iterator temp = *this;
            ++(*this);
            return temp;
         }

         bool operator==(const Iterator& other) const {
            return lvm == other.lvm && index == other.index;
         }

         value_type operator*() const {
            return lvm->loadValue(lvm->relevantMembers[index]);
         }
      };
      static_assert(std::input_iterator<Iterator>);
      friend Iterator;

      Iterator begin() {
         return Iterator(this, 0);
      }

      Iterator end() {
         return Iterator(this, std::distance(relevantMembers.begin(), relevantMembers.end()));
      }

      private:
      mlir::Value loadValue(const Member& member) {
         ensureRefIsRefType();
         const MemberInfo& memberInfo = esh.memberInfos.at(member);
         mlir::Value value = rewriter.create<util::LoadElementOp>(loc, memberInfo.stored, ref, memberInfo.offset);
         if (memberInfo.isNullable) {
            populateNullBitSet();
            assert(nullBitSet);
            mlir::Value isNull = rewriter.create<util::IsBitSetConstOp>(loc, rewriter.getI1Type(), *nullBitSet, memberInfo.nullBitOffset);
            value = rewriter.create<db::AsNullableOp>(loc, db::NullableType::get(rewriter.getContext(), memberInfo.stored), value, isNull);
            nullBitCache.insert({member, isNull});
         }
         return value;
      }

      void populateNullBitSet() {
         if (nullBitSet) {
            return;
         }
         assert(esh.nullBitsetType && "NullBitSetType must be set if one of the fields is nullable.");
         nullBitSet = rewriter.create<util::LoadElementOp>(loc, esh.nullBitsetType, ref, esh.nullBitSetPos);
      }

      void ensureRefIsRefType() {
         if (!refIsRefType) {
            ref = esh.ensureRefType(ref, rewriter, loc);
            refIsRefType = true;
         }
      }
   };

   mlir::TupleType getStorageType() const {
      return storageType;
   }
   util::RefType getRefType() const {
      return util::RefType::get(members.getContext(), getStorageType());
   }
   mlir::Value ensureRefType(mlir::Value ref, mlir::OpBuilder& rewriter, mlir::Location loc) const {
      auto refType = mlir::cast<util::RefType>(ref.getType());
      auto expectedType = getRefType();
      if (refType != expectedType) {
         ref = rewriter.create<util::GenericMemrefCastOp>(loc, expectedType, ref);
      }
      return ref;
   }
   llvm::SmallVector<mlir::Value> resolve(mlir::Operation* op, subop::ColumnRefMemberMappingAttr mapping, ColumnMapping columnMapping) {
      llvm::SmallVector<mlir::Value> result;
      for (auto m : members.getMembers()) {
         result.push_back(columnMapping.resolve(op, mapping.getColumnRef(m)));
      }
      return result;
   }
   LazyValueMap getValueMap(mlir::Value ref, mlir::OpBuilder& rewriter, mlir::Location loc, ArrayAttr relevantMembers = {}) {
      llvm::SmallVector<Member> relevantMembersVec;
      if (relevantMembers) {
         for (auto mAttr : relevantMembers) {
            relevantMembersVec.push_back(mlir::cast<subop::MemberAttr>(mAttr).getMember());
         }
      }
      return LazyValueMap(ref, rewriter, loc, *this, relevantMembers ? relevantMembersVec : std::optional<llvm::SmallVector<Member>>());
   }
   template <class L>
   void storeOrderedValues(mlir::Value ref, L list, mlir::OpBuilder& rewriter, mlir::Location loc) {
      auto values = getValueMap(ref, rewriter, loc);
      auto membersList = members.getMembers();
      for (size_t i = 0; i < membersList.size() && i < list.size(); ++i) {
         values.set(membersList[i], list[i]);
      }
      values.store();
   }

   void storeFromColumns(subop::ColumnRefMemberMappingAttr mapping, ColumnMapping& columnMapping, mlir::Value ref, mlir::OpBuilder& rewriter, mlir::Location loc) {
      auto values = getValueMap(ref, rewriter, loc);
      for (auto x : mapping.getMapping()) {
         values.set(x.first, columnMapping.resolve(op, x.second));
      }
      values.store();
   }
   void loadIntoColumns(subop::ColumnDefMemberMappingAttr mapping, ColumnMapping& columnMapping, mlir::Value ref, mlir::OpBuilder& rewriter, mlir::Location loc) {
      auto values = getValueMap(ref, rewriter, loc);
      for (auto x : mapping.getMapping()) {
         if (memberInfos.contains(x.first)) {
            columnMapping.define(x.second, values.get(x.first));
         }
      }
   }
};

// The {keys, values} pair and the whole entry {next, hash, {keys, values}} of a chained hash table,
// for the state types that have key and value members and an optional per-entry lock: HashMapType,
// PreAggrHtFragmentType, PreAggrHtType.
template <class HtType>
mlir::TupleType getHtKVType(HtType t, mlir::TypeConverter& converter) {
   auto keyTupleType = EntryStorageHelper(nullptr, t.getKeyMembers(), false, &converter).getStorageType();
   auto valTupleType = EntryStorageHelper(nullptr, t.getValueMembers(), t.getWithLock(), &converter).getStorageType();
   return mlir::cast<mlir::TupleType>(converter.convertType(mlir::TupleType::get(t.getContext(), {keyTupleType, valTupleType})));
}
template <class HtType>
mlir::TupleType getHtEntryType(HtType t, mlir::TypeConverter& converter) {
   auto i8PtrType = util::RefType::get(t.getContext(), IntegerType::get(t.getContext(), 8));
   return mlir::TupleType::get(t.getContext(), {i8PtrType, mlir::IndexType::get(t.getContext()), getHtKVType(t, converter)});
}
// The storage of one slot of an OA multimap (a join's open-addressing table): [hash (index),
// keys..., values...], the buffer entry its build copies from.
inline EntryStorageHelper getOAMultiMapSlotStorage(mlir::Operation* op, subop::OAMultiMapType t, mlir::TypeConverter* typeConverter) {
   llvm::SmallVector<subop::Member> slotMembers;
   for (auto m : t.getKeyMembers().getMembers()) slotMembers.push_back(m);
   for (auto m : t.getValueMembers().getMembers()) slotMembers.push_back(m);
   return EntryStorageHelper(op, subop::StateMembersAttr::get(t.getContext(), slotMembers), false, typeConverter, {mlir::IndexType::get(t.getContext())});
}
inline mlir::TupleType getHashMultiMapEntryType(subop::HashMultiMapType t, mlir::TypeConverter& converter) {
   auto keyTupleType = EntryStorageHelper(nullptr, t.getKeyMembers(), false, &converter).getStorageType();
   auto i8PtrType = util::RefType::get(t.getContext(), IntegerType::get(t.getContext(), 8));
   return mlir::TupleType::get(t.getContext(), {i8PtrType, mlir::IndexType::get(t.getContext()), i8PtrType, keyTupleType});
}
inline mlir::TupleType getHashMultiMapValueType(subop::HashMultiMapType t, mlir::TypeConverter& converter) {
   auto valTupleType = EntryStorageHelper(nullptr, t.getValueMembers(), false, &converter).getStorageType();
   auto i8PtrType = util::RefType::get(t.getContext(), IntegerType::get(t.getContext(), 8));
   return mlir::TupleType::get(t.getContext(), {i8PtrType, valTupleType});
}
} // namespace lingodb::compiler::subop_to_cf
