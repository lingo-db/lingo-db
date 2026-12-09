#include "lingodb/runtime/storage/LingoDBTable.h"
#include "lingodb/catalog/Defs.h"
#include "lingodb/runtime/ArrowView.h"
#include "lingodb/runtime/ExecutionContext.h"
#include "lingodb/runtime/storage/Restrictions.h"
#include "lingodb/scheduler/Tasks.h"
#include "lingodb/utility/Serialization.h"
#include "lingodb/utility/Tracer.h"

#include <arrow/builder.h>
#include <arrow/compute/api.h>
#include <arrow/io/api.h>
#include <arrow/ipc/api.h>
#include <arrow/table.h>

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <random>
#include <ranges>
#include <shared_mutex>
namespace {
namespace utility = lingodb::utility;
static utility::Tracer::Event processMorsel("TableScan", "morsel", false);

static utility::Tracer::Event processMorselSingle("TableScan", "single morsel", false);

std::vector<lingodb::runtime::LingoDBTable::TableChunk> loadTable(std::string name) {
   auto inputFile = arrow::io::ReadableFile::Open(name).ValueOrDie();
   auto batchReader = arrow::ipc::RecordBatchFileReader::Open(inputFile).ValueOrDie();
   std::vector<lingodb::runtime::LingoDBTable::TableChunk> batches;
   size_t currRowId = 0;
   for (int i = 0; i < batchReader->num_record_batches(); i++) {
      auto batch = batchReader->ReadRecordBatch(i).ValueOrDie();
      batches.push_back(lingodb::runtime::LingoDBTable::TableChunk(batch, currRowId));
      currRowId += batch->num_rows();
   }
   return batches;
}
void storeTable(std::string file, std::shared_ptr<arrow::Schema> schema, const std::vector<lingodb::runtime::LingoDBTable::TableChunk>& data) {
   auto inputFile = arrow::io::FileOutputStream::Open(file).ValueOrDie();
   auto batchWriter = arrow::ipc::MakeFileWriter(inputFile, schema).ValueOrDie();
   for (auto& batch : data) {
      if (!batchWriter->WriteRecordBatch(*batch.data()).ok()) {
         throw std::runtime_error("could not store table");
      }
   }
   auto close1 = batchWriter->Close();
   if (!close1.ok()) {
      throw std::runtime_error("could not store table:" + close1.ToString());
   }
   if (!inputFile->Close().ok()) {
      throw std::runtime_error("could not store table");
   }
}
/*
 * Create sample from arrow table
 */

template <typename I>
class BoxedIntegerIterator {
   I i;

   public:
   typedef I difference_type;
   typedef I value_type;
   typedef I pointer;
   typedef I reference;
   typedef std::random_access_iterator_tag iterator_category;

   BoxedIntegerIterator(I i) : i{i} {}

   bool operator==(BoxedIntegerIterator<I>& other) { return i == other.i; }
   I operator-(BoxedIntegerIterator<I>& other) { return i - other.i; }
   I operator++() { return i++; }
   I operator*() { return i; }
};
std::shared_ptr<arrow::RecordBatch> createSample(const std::vector<lingodb::runtime::LingoDBTable::TableChunk>& data) {
   size_t numRows = 0;
   for (auto& batch : data) {
      numRows += batch.data()->num_rows();
   }
   if (numRows == 0) {
      return std::shared_ptr<arrow::RecordBatch>();
   }
   std::vector<size_t> result;

   auto rng = std::mt19937{std::random_device{}()};

   // sample five values without replacement from [1, 100]
   std::sample(
      BoxedIntegerIterator<size_t>{0l}, BoxedIntegerIterator<size_t>{numRows},
      std::back_inserter(result), std::min<size_t>(numRows, 1024ull), rng);
   std::sort(result.begin(), result.end());
   size_t currPos = 0;
   size_t currBatch = 0;
   size_t batchStart = 0;
   std::vector<std::shared_ptr<arrow::RecordBatch>> sampleData;
   while (currPos < result.size()) {
      std::vector<size_t> fromCurrentBatch;
      while (currPos < result.size() && result[currPos] < batchStart + data[currBatch].data()->num_rows()) {
         fromCurrentBatch.push_back(result[currPos] - batchStart);
         currPos++;
      }
      if (fromCurrentBatch.size() > 0) {
         arrow::NumericBuilder<arrow::Int32Type> numericBuilder;
         for (auto i : fromCurrentBatch) {
            if (!numericBuilder.Append(i).ok()) {
               throw std::runtime_error("could not create sample");
            }
         }
         auto indices = numericBuilder.Finish().ValueOrDie();
         std::vector<arrow::Datum> args({data[currBatch].data(), indices});
         auto res = arrow::compute::CallFunction("take", args).ValueOrDie();
         sampleData.push_back(res.record_batch());
      }
      batchStart += data[currBatch].data()->num_rows();
      currBatch++;
   }
   return arrow::Table::FromRecordBatches(sampleData).ValueOrDie()->CombineChunksToBatch().ValueOrDie();
}

std::shared_ptr<arrow::DataType> toPhysicalType(lingodb::catalog::Type t) {
   using TypeId = lingodb::catalog::LogicalTypeId;
   switch (t.getTypeId()) {
      case TypeId::BOOLEAN:
         return arrow::boolean();
      case TypeId::INT:
         switch (t.getInfo<lingodb::catalog::IntTypeInfo>()->getBitWidth()) {
            case 8:
               return arrow::int8();
            case 16:
               return arrow::int16();
            case 32:
               return arrow::int32();
            case 64:
               return arrow::int64();
            default:
               throw std::runtime_error("unsupported bit width");
         }
      case TypeId::FLOAT:
         return arrow::float32();
      case TypeId::DOUBLE:
         return arrow::float64();
      case TypeId::DECIMAL:
         return arrow::decimal128(t.getInfo<lingodb::catalog::DecimalTypeInfo>()->getPrecision(),
                                  t.getInfo<lingodb::catalog::DecimalTypeInfo>()->getScale());
      case TypeId::DATE: {
         auto dateUnit = t.getInfo<lingodb::catalog::DateTypeInfo>()->getUnit();
         switch (dateUnit) {
            case lingodb::catalog::DateTypeInfo::DateUnit::DAY:
               return arrow::date32();
            case lingodb::catalog::DateTypeInfo::DateUnit::MILLIS:
               return arrow::date64();
         }
      }
      case TypeId::TIMESTAMP: {
         arrow::TimeUnit::type timeUnit;
         auto logicalTimeUnit = t.getInfo<lingodb::catalog::TimestampTypeInfo>()->getUnit();
         switch (logicalTimeUnit) {
            case lingodb::catalog::TimestampTypeInfo::TimestampUnit::NANOS:
               timeUnit = arrow::TimeUnit::NANO;
               break;
            case lingodb::catalog::TimestampTypeInfo::TimestampUnit::MICROS:
               timeUnit = arrow::TimeUnit::MICRO;
               break;
            case lingodb::catalog::TimestampTypeInfo::TimestampUnit::MILLIS:
               timeUnit = arrow::TimeUnit::MILLI;
               break;
            case lingodb::catalog::TimestampTypeInfo::TimestampUnit::SECONDS:
               timeUnit = arrow::TimeUnit::SECOND;
               break;
         }
         return arrow::timestamp(timeUnit);
      }
      case TypeId::INTERVAL: {
         auto intervalUnit = t.getInfo<lingodb::catalog::IntervalTypeInfo>()->getUnit();
         switch (intervalUnit) {
            case lingodb::catalog::IntervalTypeInfo::IntervalUnit::DAYTIME:
               return arrow::day_time_interval();
            case lingodb::catalog::IntervalTypeInfo::IntervalUnit::MONTH:
               return arrow::month_interval();
         }
      }
      case TypeId::CHAR: {
         if (t.getInfo<lingodb::catalog::CharTypeInfo>()->getLength() == 1) {
            return arrow::fixed_size_binary(4);
         }
         return arrow::utf8();
      }
      case TypeId::STRING:
         return arrow::utf8();
      default:
         throw std::runtime_error("unsupported type");
   }
}

} // namespace

namespace lingodb::runtime {
LingoDBTable::TableChunk::TableChunk(std::shared_ptr<arrow::RecordBatch> data, size_t startRowId) : internalData(data), startRowId(startRowId), numRows(data->num_rows()) {
   std::vector<size_t> bufferStart;
   for (auto colId = 0; colId < data->num_columns(); colId++) {
      auto arrayData = data->column(colId)->data();
      size_t currBufId = buffers.size();
      for (size_t i = 0; i < arrayData->buffers.size(); i++) {
         auto buffer = arrayData->buffers[i];
         if (buffer) {
            buffers.push_back(buffer->data());
         } else {
            buffers.push_back(nullptr);
         }
      }
      if (!buffers[currBufId]) {
         if (numRows > ArrayView::maxNullCount) {
            throw std::runtime_error("LingoDBTable: too many nulls in column");
         }
         buffers[currBufId] = ArrayView::validData.data();
      }
      bufferStart.push_back(currBufId);
   }
   for (auto colId = 0; colId < data->num_columns(); colId++) {
      auto arrayData = data->column(colId)->data();
      columnInfo.push_back(ArrayView{.length = (int32_t) arrayData->length, .nullCount = (int32_t) arrayData->null_count, .offset = (int32_t) arrayData->offset, .nBuffers = static_cast<int32_t>(arrayData->buffers.size()), .nChildren = static_cast<int32_t>(arrayData->child_data.size()), .buffers = &buffers[bufferStart.at(colId)], .children = nullptr});
   }
}

std::unique_ptr<LingoDBTable> LingoDBTable::create(const catalog::CreateTableDef& def) {
   arrow::FieldVector fields;
   for (auto c : def.columns) {
      fields.push_back(std::make_shared<arrow::Field>(std::string{c.getColumnName()}, toPhysicalType(c.getLogicalType())));
   }
   auto arrowSchema = std::make_shared<arrow::Schema>(fields);
   return std::make_unique<LingoDBTable>(def.name + ".arrow", arrowSchema);
}
LingoDBTable::LingoDBTable(std::string fileName, std::shared_ptr<arrow::Schema> arrowSchema) : persist(false), fileName(std::move(fileName)), sample(arrowSchema), schema(std::move(arrowSchema)), tableData(), numRows(0) {
   for (auto c : schema->fields()) {
      columnStatistics[c->name()] = catalog::ColumnStatistics(utility::HyperLogLog());
   }
}
size_t LingoDBTable::getNumColumns() const {
   return schema ? schema->num_fields() : 0;
}
void LingoDBTable::append(const std::shared_ptr<arrow::Table>& table) {
   std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
   arrow::TableBatchReader reader(table);
   std::shared_ptr<arrow::RecordBatch> nextChunk;
   while (reader.ReadNext(&nextChunk) == arrow::Status::OK()) {
      if (nextChunk) {
         batches.push_back(nextChunk);
      } else {
         break;
      }
      nextChunk.reset();
   }
   append(batches);
}
void LingoDBTable::append(const std::vector<std::shared_ptr<arrow::RecordBatch>>& toAppend) {
   ensureLoaded();
   for (auto& batch : toAppend) {
      if (batch->schema()->Equals(*schema)) {
         tableData.push_back(TableChunk{batch, numRows});
         numRows += batch->num_rows();
      } else {
         std::cout << "schema to add: " << batch->schema()->ToString() << std::endl;
         std::cout << "schema of table: " << schema->ToString() << std::endl;
         throw std::runtime_error("schema mismatch");
      }
      for (auto c : schema->fields()) {
         columnStatistics[c->name()].merge(batch->GetColumnByName(c->name()));
      }
   }
   sample = createSample(tableData);
   flush();
}
const catalog::ColumnStatistics& LingoDBTable::getColumnStatistics(std::string_view column) const {
   if (!columnStatistics.contains(column)) {
      throw std::runtime_error("MetaData: Column not found");
   }
   // the "at" is only available heterogeneously from C++26 onwards
   // https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2023/p2363r5.html
   return columnStatistics.at(std::string{column});
}
void LingoDBTable::flush() {
   if (!persist) return;
   ensureLoaded();
   storeTable(dbDir + "/" + fileName, schema, tableData);
}

std::shared_ptr<arrow::DataType> LingoDBTable::getColumnStorageType(std::string_view columnName) const {
   // this unnecessary to-string-allocation must be fixed in arrow. for now, we use this workaround
   auto field = schema->GetFieldByName(std::string{columnName});
   if (!field) {
      throw std::runtime_error("column not found");
   }
   return field->type();
}
void LingoDBTable::ensureLoaded() {
   if (!loaded) {
      loaded = true;
      if (fileName.empty() || dbDir.empty()) {
         return;
      }
      if (!std::filesystem::exists(dbDir + "/" + fileName)) {
         return;
      }
      tableData = loadTable(dbDir + "/" + fileName);
   }
}
void LingoDBTable::serialize(lingodb::utility::Serializer& serializer) const {
   serializer.writeProperty(1, fileName);
   serializer.writeProperty(2, sample);
   auto res = arrow::ipc::SerializeSchema(*schema).ValueOrDie();
   serializer.writeProperty(3, std::string_view((const char*) res->data(), res->size()));
   serializer.writeProperty(4, columnStatistics);
   serializer.writeProperty(5, numRows);
}

class BatchesWorkerResvState {
   public:
   size_t batchId;
   std::shared_mutex mutex;
   size_t resvCursor{0};
   size_t resvId{0};
   size_t unitAmount;
   // workerId steal task from
   size_t stealWorkerId{std::numeric_limits<size_t>::max()};

   bool hasMoreWork() {
      std::shared_lock<std::shared_mutex> stateLock(this->mutex);
      return resvCursor < unitAmount;
   }
   int fetchAndNextOwn(size_t splitSize, std::atomic<size_t>& startIndex, const std::vector<lingodb::runtime::LingoDBTable::TableChunk>& batches) {
      std::unique_lock<std::shared_mutex> stateLock(this->mutex);
      size_t curr = resvCursor++;

      if (curr < unitAmount) {
         return curr;
      }
      //2. if the current worker has no more work locally, try to allocate new work
      size_t localStartIndex = startIndex.fetch_add(1);
      if (localStartIndex < batches.size()) {
         auto& buffer = batches[localStartIndex];
         unitAmount = (buffer.getNumRows() + splitSize - 1) / splitSize;
         resvCursor = 1;
         resvId = 0;
         batchId = localStartIndex;

         return 0;
      }
      return -1;
   }
   int fetchAndNext() {
      std::unique_lock<std::shared_mutex> resvLock(mutex);
      size_t cur = resvCursor++;
      return cur >= unitAmount ? -1 : cur;
   }
};

class ScanBatchesTask : public lingodb::scheduler::TaskWithImplicitContext {
   std::vector<lingodb::runtime::LingoDBTable::TableChunk>& batches;
   std::vector<size_t> colIds;
   std::unique_ptr<Restrictions> restrictions;
   std::function<void(lingodb::runtime::BatchView*)> cb;
   std::vector<lingodb::runtime::BatchView> batchInfos;
   std::vector<std::vector<const ArrayView*>> arrayViewPtrs;
   std::atomic<size_t> startIndex{0};
   size_t splitSize{20000};
   std::vector<std::unique_ptr<BatchesWorkerResvState>> workerResvs;
   std::vector<std::pair<uint16_t*, uint16_t*>> selVecs;

   public:
   ScanBatchesTask(LingoDBTable& table, std::vector<lingodb::runtime::LingoDBTable::TableChunk>& batches, std::vector<size_t> colIds, std::unique_ptr<Restrictions> restrictions, const std::function<void(lingodb::runtime::BatchView*)>& cb) : batches(batches), colIds(colIds), restrictions(std::move(restrictions)), cb(cb) {
      size_t smallerSplitSize = std::max(1000ul, table.getNumRows() / (lingodb::scheduler::getNumWorkers() * 2));
      if (smallerSplitSize < splitSize) {
         splitSize = smallerSplitSize;
      }
      for (size_t i = 0; i < lingodb::scheduler::getNumWorkers(); i++) {
         batchInfos.emplace_back(lingodb::runtime::BatchView());
         arrayViewPtrs.emplace_back(std::vector<const ArrayView*>(colIds.size()));
         batchInfos[i].arrays = arrayViewPtrs[i].data();
         selVecs.emplace_back(std::make_pair(new uint16_t[splitSize], new uint16_t[splitSize]));
         workerResvs.emplace_back(std::make_unique<BatchesWorkerResvState>());
      }
   }
   void unitRun(size_t batchId, int unitId) {
      auto& chunk = batches[batchId];
      if (unitId < 0) {
         return;
      }
      auto [selVec1, selVec2] = selVecs[lingodb::scheduler::currentWorkerId()];
      size_t begin = splitSize * unitId;
      size_t len = std::min(begin + splitSize, chunk.getNumRows()) - begin;
      BatchView& batchView = batchInfos[lingodb::scheduler::currentWorkerId()];
      batchView.offset = begin;
      batchView.selectionVector = BatchView::defaultSelectionVector.data();
      batchView.length = std::min(static_cast<size_t>(chunk.getNumRows() - begin), len);

      for (size_t i = 0; i < colIds.size(); i++) {
         batchView.arrays[i] = chunk.getArrayView(colIds[i]);
      }
      auto [newLen, selVec] = restrictions->applyFilters(begin, batchView.length, selVec1, selVec2, [&](size_t colId) {
         return chunk.getArrayView(colId);
      });
      batchView.length = newLen;
      batchView.selectionVector = selVec;
      if (batchView.length > 0) {
         utility::Tracer::Trace trace(processMorsel);
         cb(&batchView);
      }
   }

   bool allocateWork() override {
      // quick check for exhaust. workExhausted is true if there is no more buffer or no more
      // work unit in own local state or steal from other workers.
      if (workExhausted.load()) {
         return false;
      }

      //1. if the current worker has more work locally, do it
      auto* state = workerResvs[lingodb::scheduler::currentWorkerId()].get();
      auto id = state->fetchAndNextOwn(splitSize, startIndex, batches);
      if (id != -1) {
         state->resvId = id;
         return true;
      }

      //3. if the current worker has no more work locally and no more work globally, try to steal work from the worker we stole from last time
      if (state->stealWorkerId != std::numeric_limits<size_t>::max()) {
         auto* other = workerResvs[state->stealWorkerId].get();
         if (other->hasMoreWork()) {
            auto id = other->fetchAndNext();
            if (id != -1) {
               state->resvId = id;
               return true;
            }
         }
         state->stealWorkerId = std::numeric_limits<size_t>::max();
      }
      //4. if the current worker has no more work locally and no more work globally, try to steal work from other workers
      for (size_t i = 1; i < workerResvs.size(); i++) {
         // make sure index of worker to steal never exceed worker number limits
         auto idx = (lingodb::scheduler::currentWorkerId() + i) % workerResvs.size();
         auto* other = workerResvs[idx].get();
         if (other->hasMoreWork()) {
            auto id = other->fetchAndNext();
            if (id != -1) {
               // only current worker can modify its onw stealWorkerId. no need to lock
               state->stealWorkerId = idx;
               state->resvId = id;
               return true;
            }
         }
      }

      workExhausted.store(true);
      return false;
   }
   void performWork() override {
      auto* state = workerResvs[lingodb::scheduler::currentWorkerId()].get();
      if (state->stealWorkerId != std::numeric_limits<size_t>::max()) {
         auto* other = workerResvs[state->stealWorkerId].get();
         unitRun(other->batchId, state->resvId);
         return;
      }
      unitRun(state->batchId, state->resvId);
   }
   ~ScanBatchesTask() {
      for (auto& selVec : selVecs) {
         delete[] selVec.first;
         delete[] selVec.second;
      }
   }
};
std::unique_ptr<LingoDBTable> LingoDBTable::deserialize(lingodb::utility::Deserializer& deserializer) {
   auto fileName = deserializer.readProperty<std::string>(1);
   auto sample = deserializer.readProperty<catalog::Sample>(2);
   auto schemaData = deserializer.readProperty<std::string>(3);
   arrow::ipc::DictionaryMemo dictMemo;
   auto bufferReader = arrow::io::BufferReader::FromString(schemaData);
   auto schema = arrow::ipc::ReadSchema(bufferReader.get(), &dictMemo).ValueOrDie();
   auto columnStatistics = deserializer.readProperty<LingoDBTable::ColumnStatisticsMap>(4);
   auto numRows = deserializer.readProperty<size_t>(5);
   return std::make_unique<LingoDBTable>(fileName, schema, numRows, sample, columnStatistics);
}

class ScanBatchesSingleThreadedTask : public lingodb::scheduler::TaskWithImplicitContext {
   std::vector<lingodb::runtime::LingoDBTable::TableChunk>& batches;
   std::vector<size_t> colIds;
   std::unique_ptr<Restrictions> restrictions;
   std::function<void(lingodb::runtime::BatchView*)> cb;

   public:
   ScanBatchesSingleThreadedTask(std::vector<lingodb::runtime::LingoDBTable::TableChunk>& batches, std::vector<size_t> colIds, std::unique_ptr<Restrictions> restrictions, const std::function<void(lingodb::runtime::BatchView*)>& cb) : batches(batches), colIds(colIds), restrictions(std::move(restrictions)), cb(cb) {
   }

   bool allocateWork() override {
      if (!workExhausted.exchange(true)) {
         return true;
      }
      return false;
   }
   void performWork() override {
      BatchView batchView;
      std::vector<const ArrayView*> arrayViewPtrs(colIds.size());
      batchView.arrays = arrayViewPtrs.data();
      batchView.offset = 0;
      batchView.length = 0;
      uint16_t* selVec1 = new uint16_t[BatchView::maxBatchSize];
      uint16_t* selVec2 = new uint16_t[BatchView::maxBatchSize];

      for (auto& batch : batches) {
         utility::Tracer::Trace trace(processMorselSingle);
         for (size_t start = 0; start < batch.getNumRows(); start += BatchView::maxBatchSize) {
            size_t len = batch.getNumRows() - start;
            batchView.offset = start;
            batchView.length = len;
            for (size_t i = 0; i < colIds.size(); i++) {
               batchView.arrays[i] = batch.getArrayView(colIds[i]);
            }
            // apply restrictions
            auto [newLen, selVec] = restrictions->applyFilters(start, len, selVec1, selVec2, [&](size_t colId) { return batch.getArrayView(colId); });
            batchView.length = newLen;
            batchView.selectionVector = selVec;
            if (batchView.length > 0) {
               cb(&batchView);
            }
         }
         trace.stop();
      }
      delete[] selVec1;
      delete[] selVec2;
   }
   ~ScanBatchesSingleThreadedTask() {
   }
};

std::unique_ptr<scheduler::Task> LingoDBTable::createScanTask(const ScanConfig& scanConfig) {
   ensureLoaded();
   std::vector<size_t> colIds;
   for (const auto& c : scanConfig.columns) {
      auto colId = schema->GetFieldIndex(c);
      assert(colId >= 0);
      colIds.push_back(colId);
   }
   auto restrictions = lingodb::runtime::Restrictions::create(scanConfig.filters, *schema);
   if (scanConfig.parallel) {
      return std::make_unique<ScanBatchesTask>(*this, tableData, colIds, std::move(restrictions), scanConfig.cb);
   } else {
      return std::make_unique<ScanBatchesSingleThreadedTask>(tableData, colIds, std::move(restrictions), scanConfig.cb);
   }
}

std::pair<const LingoDBTable::TableChunk*, size_t> LingoDBTable::getByRowId(size_t rowId) const {
   auto res = std::upper_bound(tableData.begin(), tableData.end(), rowId, [](size_t rowId, const TableChunk& chunk) { return rowId < chunk.startRowId + chunk.numRows; });
   if (res == tableData.end()) {
      throw std::runtime_error("row id out of bounds");
   }
   auto& chunk = *res;
   return {&chunk, rowId - chunk.startRowId};
}

size_t LingoDBTable::getColIndex(std::string colName) {
   return schema->GetFieldIndex(colName);
}

void LingoDBTable::freeGPUCache() {
   if (!gpuCache) return;
   auto& gpuManager = getCurrentExecutionContext()->getGPUMemManager();
   if (gpuCache->buffersGPUPtr) {
      gpuManager.freeArray(reinterpret_cast<uint8_t*>(gpuCache->buffersGPUPtr));
   }
   if (gpuCache->arrayViewsGPU) {
      gpuManager.freeArray(reinterpret_cast<uint8_t*>(gpuCache->arrayViewsGPU));
   }
   if (gpuCache->arrayViewsGpuPtr) {
      gpuManager.freeArray(reinterpret_cast<uint8_t*>(const_cast<ArrayView**>(gpuCache->arrayViewsGpuPtr)));
   }
   if (gpuCache->batchViewsGpuPtr) {
      gpuManager.freeArray(reinterpret_cast<uint8_t*>(gpuCache->batchViewsGpuPtr));
   }
   for (auto& [colIds, projection] : gpuCache->projections) {
      if (projection.arrayViewsGpuPtr) {
         gpuManager.freeArray(reinterpret_cast<uint8_t*>(const_cast<ArrayView**>(projection.arrayViewsGpuPtr)));
      }
      if (projection.batchViewsGpuPtr) {
         gpuManager.freeArray(reinterpret_cast<uint8_t*>(projection.batchViewsGpuPtr));
      }
   }
   gpuCache.reset();
}

void LingoDBTable::ensureColumnsOnGPU(ExecutionContext& ctx, const std::vector<size_t>& colIds) {
   ensureLoaded();
   auto& gpuManager = ctx.getGPUMemManager();
   static std::mutex createCacheMutex;
   // A manager that reclaims every array with the query (Metal) also reclaimed the metadata arrays
   // below: the cache is then built anew, with nothing to free.
   const auto staleCache = [&] { return !gpuManager.keepsArraysAcrossQueries() && gpuCache->createdInQuery != gpuManager.currentQuery(); };
   if (std::lock_guard<std::mutex> createLock(createCacheMutex); !gpuCache || staleCache()) {
      // Scan metadata for the whole table: an ArrayView per (chunk, column), pointing into one
      // device array of buffer pointers. No column data yet.
      auto cache = std::make_unique<GPUCachePublic>();
      const size_t nColumns = schema->num_fields();
      cache->nColumns = nColumns;
      cache->nBatchViews = tableData.size();
      cache->createdInQuery = gpuManager.currentQuery();
      cache->columnFetchedInQuery.assign(nColumns, 0);
      cache->columnBufferStart.reserve(nColumns * tableData.size());
      size_t numBuffers = 0;
      for (const auto& chunk : tableData) {
         for (size_t col = 0; col < nColumns; col++) {
            cache->columnBufferStart.push_back(numBuffers);
            numBuffers += chunk.data()->column_data(col)->buffers.size();
         }
      }
      cache->buffers.assign(numBuffers, nullptr);
      cache->nBuffers = numBuffers;
      cache->buffersGPUPtr = reinterpret_cast<uint8_t**>(gpuManager.getPtrForArray(numBuffers * sizeof(uint8_t*)));
      std::vector<ArrayView> arrayViews;
      arrayViews.reserve(nColumns * tableData.size());
      for (const auto& chunk : tableData) {
         for (size_t col = 0; col < nColumns; col++) {
            const auto& arrayData = chunk.data()->column_data(col);
            arrayViews.push_back(ArrayView{
               .length = static_cast<int32_t>(arrayData->length),
               .nullCount = static_cast<int32_t>(arrayData->null_count),
               .offset = static_cast<int32_t>(arrayData->offset),
               .nBuffers = static_cast<int32_t>(arrayData->buffers.size()),
               .nChildren = static_cast<int32_t>(arrayData->child_data.size()),
               .buffers = static_cast<const void**>(static_cast<void*>(&cache->buffersGPUPtr[cache->columnBufferStart[arrayViews.size()]])),
               .children = nullptr});
         }
      }
      cache->arrayViewsGPU = reinterpret_cast<ArrayView*>(gpuManager.getPtrForArray(arrayViews.size() * sizeof(ArrayView)));
      gpuManager.moveToDevice(reinterpret_cast<uint8_t*>(arrayViews.data()), reinterpret_cast<uint8_t*>(cache->arrayViewsGPU), arrayViews.size() * sizeof(ArrayView), true);
      gpuCache = std::move(cache);
   }

   std::lock_guard<std::mutex> lock(gpuCache->mutex);
   const uint64_t query = gpuManager.currentQuery();
   std::vector<size_t> toFetch;
   for (size_t col : colIds) {
      if (gpuCache->columnFetchedInQuery[col] != query) {
         gpuCache->columnFetchedInQuery[col] = query;
         toFetch.push_back(col);
      }
   }
   if (toFetch.empty()) return;
   // Fetching pins the buffers for this query; one that was evicted since is uploaded again.
   // Chunk by chunk, as on amd-gpu-tpcds: the columns of a chunk end up next to each other.
   bool buffersChanged = false;
   auto* dummyValidData = gpuManager.fetchArray(ArrayView::validData.data(), ArrayView::validData.size(), false);
   for (size_t chunkId = 0; chunkId < tableData.size(); chunkId++) {
      for (size_t col : toFetch) {
         const auto& arrowBuffers = tableData[chunkId].data()->column_data(col)->buffers;
         uint8_t** deviceBuffers = &gpuCache->buffers[gpuCache->columnBufferStart[chunkId * gpuCache->nColumns + col]];
         for (size_t i = 0; i < arrowBuffers.size(); i++) {
            uint8_t* devicePtr = nullptr;
            if (arrowBuffers[i] && arrowBuffers[i]->size() > 0) {
               devicePtr = gpuManager.fetchArray(reinterpret_cast<uint8_t*>(arrowBuffers[i]->address()), arrowBuffers[i]->size(), false);
            } else if (i == 0 || arrowBuffers[i]) {
               // No validity buffer: all valid. An empty buffer (e.g. the data of an all-empty string
               // column) is never read, but kernels may still form pointers into it.
               devicePtr = dummyValidData;
            }
            buffersChanged |= deviceBuffers[i] != devicePtr;
            deviceBuffers[i] = devicePtr;
         }
      }
   }
   if (buffersChanged) {
      // The device array is small (8 bytes per buffer of the table), so it is rewritten as a whole.
      // Entries of columns that a running kernel reads do not change value.
      gpuManager.moveToDevice(reinterpret_cast<uint8_t*>(gpuCache->buffers.data()), reinterpret_cast<uint8_t*>(gpuCache->buffersGPUPtr), gpuCache->buffers.size() * sizeof(uint8_t*), false);
      gpuManager.syncStream();
   }
}

const LingoDBTable::GPUCachePublic::Projection& LingoDBTable::getGPUProjection(ExecutionContext& ctx, const std::vector<size_t>& colIds) {
   assert(gpuCache && "ensureColumnsOnGPU must run first");
   auto& gpuManager = ctx.getGPUMemManager();
   std::lock_guard<std::mutex> lock(gpuCache->mutex);
   // The projected ArrayView*/BatchView arrays depend only on (table, colIds), so build and upload
   // them once and memoize; scans of the same columns then only pay the map lookup instead of two
   // host rebuilds, two H2D copies and a blocking syncStream.
   auto [it, inserted] = gpuCache->projections.try_emplace(colIds);
   if (inserted) {
      const size_t numBatches = gpuCache->nBatchViews;
      size_t numArrays = numBatches * colIds.size();
      const ArrayView** arrayViewsGpuPtr = reinterpret_cast<const ArrayView**>(gpuManager.getPtrForArray(numArrays * sizeof(ArrayView*)));
      std::vector<ArrayView*> arrayViewsPtr(numArrays);
      for (size_t i = 0; i < numBatches; i++) {
         for (size_t j = 0; j < colIds.size(); j++) {
            arrayViewsPtr[i * colIds.size() + j] = &gpuCache->arrayViewsGPU[i * gpuCache->nColumns + colIds[j]];
         }
      }
      gpuManager.moveToDevice(
         reinterpret_cast<uint8_t*>(arrayViewsPtr.data()),
         reinterpret_cast<uint8_t*>(arrayViewsGpuPtr),
         numArrays * sizeof(ArrayView*),
         false);
      std::vector<BatchView> batchViews(tableData.size());
      for (size_t i = 0; i < tableData.size(); i++) {
         auto& batchView = batchViews[i];
         batchView.length = tableData[i].data()->num_rows();
         batchView.offset = 0;
         batchView.arrays = &arrayViewsGpuPtr[i * colIds.size()];
         batchView.selectionVector = nullptr; // currently not used, but could be set to defaultSelectionVector if needed
      }
      BatchView* newBatchViewsGpuPtr = reinterpret_cast<BatchView*>(gpuManager.getPtrForArray(batchViews.size() * sizeof(BatchView)));
      gpuManager.moveToDevice(
         reinterpret_cast<uint8_t*>(batchViews.data()),
         reinterpret_cast<uint8_t*>(newBatchViewsGpuPtr),
         batchViews.size() * sizeof(BatchView),
         false);
      // The copies above are stream-ordered; drain once so the device arrays are
      // visible before any kernel dereferences them. Only on the miss path.
      gpuManager.syncStream();
      it->second.arrayViewsGpuPtr = arrayViewsGpuPtr;
      it->second.batchViewsGpuPtr = newBatchViewsGpuPtr;
   }
   return it->second;
}

} // namespace lingodb::runtime
