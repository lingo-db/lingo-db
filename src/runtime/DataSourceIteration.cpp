#include "lingodb/runtime/DataSourceIteration.h"
//TODO remove
#include "../../include/lingodb/runtime/DatasourceRestrictionProperty.h"
#include "json.h"
#include "lingodb/catalog/TableCatalogEntry.h"
#include "lingodb/compiler/Dialect/TupleStream/Column.h"
#include "lingodb/runtime/ExternalDataSourceProperty.h"
#include "lingodb/runtime/storage/TableStorage.h"
#include "lingodb/scheduler/Scheduler.h"
#include "lingodb/scheduler/Tasks.h"
#include <iterator>
#include <numeric>

#include "lingodb/utility/Tracer.h"

#include <arrow/array.h>
#include <arrow/table.h>
#include <lingodb/runtime/storage/LingoDBTable.h>
namespace utility = lingodb::utility;
namespace {

static utility::Tracer::Event tableScan("Tablescan", "tableScan");
static utility::Tracer::Event tableScanGPU("TablescanGPU", "tableScan");
static utility::Tracer::Event tableScanGPUKernel("TablescanGPU", "kernel");

class TableSource : public lingodb::runtime::DataSource {
   lingodb::runtime::TableStorage& tableStorage;
   std::unordered_map<std::string, std::string> memberToColumn;
   std::vector<lingodb::runtime::FilterDescription> restrictions;

   public:
   TableSource(lingodb::runtime::TableStorage& tableStorage, std::unordered_map<std::string, std::string> memberToColumn, std::vector<lingodb::runtime::FilterDescription> restrictions) : tableStorage(tableStorage), memberToColumn(memberToColumn), restrictions(restrictions) {}
   void iterate(bool parallel, std::vector<std::string> members, const std::function<void(lingodb::runtime::BatchView*)>& cb) override {
      std::vector<std::string> columns;
      for (const auto& member : members) {
         columns.push_back(memberToColumn.at(member));
      }
      auto scanTask = tableStorage.createScanTask({parallel, columns, restrictions, cb});
      lingodb::scheduler::awaitChildTask(std::move(scanTask));
   }
   void iterateGPU(bool parallel, bool gpu, std::vector<std::string> members, bool probes, int32_t warpBufferBytes, const std::function<void(lingodb::runtime::BatchView*, int32_t, int32_t, int32_t, void*)>& cb) override {
      namespace runtime = lingodb::runtime;
      auto* executionContext = runtime::getCurrentExecutionContext();
      // std::cout << "Running over ... batches, parallel=" << parallel << ", gpu=" << gpu << "\n";
      assert(&executionContext->getGPUMemManager());
      auto& gpuManager = executionContext->getGPUMemManager();
      lingodb::runtime::LingoDBTable* table = dynamic_cast<lingodb::runtime::LingoDBTable*>(&tableStorage);
      std::vector<size_t> colIds;
      for (auto member : members) {
         auto colId = table->getColIndex(memberToColumn.at(member));
         if (colId == static_cast<size_t>(-1)) {
            throw std::runtime_error("Column not found");
         }
         colIds.push_back(colId);
      }

      // Normally a no-op: the scanned tables are uploaded before the timed execution
      // (DataSource::preloadForGPUScan), and the projection is memoized per (table, columns).
      table->ensureColumnsOnGPU(*executionContext, colIds);
      const auto& projection = table->getGPUProjection(*executionContext, colIds);
      int64_t numBatchesInSet = static_cast<int64_t>(table->getGPUCache()->nBatchViews);
      auto [gridDimX, blockDimX] = gpuManager.getScanLaunchGeometry(numBatchesInSet, probes, warpBufferBytes);
      // The BatchView array is owned by the table's GPU cache; it must not be freed here.
      cb(projection.batchViewsGpuPtr, numBatchesInSet, gridDimX, blockDimX, gpuManager.getThreadStream());
   }
};
} // end namespace

void lingodb::runtime::DataSourceIteration::end(DataSourceIteration* iteration) {
   delete iteration;
}

lingodb::runtime::DataSourceIteration* lingodb::runtime::DataSourceIteration::init(DataSource* dataSource, lingodb::runtime::VarLen32 rawMembers) {
   //TODO remove init
   nlohmann::json descr = nlohmann::json::parse(rawMembers.str());
   std::vector<std::string> members;
   for (std::string c : descr.get<nlohmann::json::array_t>()) {
      members.push_back(c);
   }
   auto* it = new DataSourceIteration(dataSource, members);
   getCurrentExecutionContext()->registerState({it, [](void* ptr) { delete reinterpret_cast<DataSourceIteration*>(ptr); }});
   return it;
}
lingodb::runtime::DataSourceIteration::DataSourceIteration(DataSource* dataSource, const std::vector<std::string>& members) : dataSource(dataSource), members(members) {
}

lingodb::runtime::DataSource* lingodb::runtime::DataSource::get(lingodb::runtime::VarLen32 description) {
   lingodb::runtime::ExecutionContext* executionContext = lingodb::runtime::getCurrentExecutionContext();
   std::string tableName;
   std::unordered_map<std::string, std::string> memberToColumn;
   std::unordered_set<FilterDescription> uniqueRestrictions;
   std::vector<FilterDescription> restrictions;

   std::string dataSourceRaw = description.str();
   auto dataSource = utility::deserializeFromHexString<ExternalDatasourceProperty>(dataSourceRaw);
   tableName = dataSource.tableName;
   for (auto& filterDesc : dataSource.filterDescriptions) {
      if (uniqueRestrictions.contains(filterDesc)) {
         continue;
      }
      uniqueRestrictions.insert(filterDesc);
      restrictions.push_back(filterDesc);
   }
   for (auto& mapping : dataSource.mapping) {
      memberToColumn[mapping.memberName] = mapping.identifier;
   }
   auto& session = executionContext->getSession();
   if (auto maybeRelation = session.getCatalog()->getTypedEntry<catalog::TableCatalogEntry>(tableName)) {
      auto relation = maybeRelation.value();

      auto* ts = new TableSource(relation->getTableStorage(), memberToColumn, restrictions);
      getCurrentExecutionContext()->registerState({ts, [](void* ptr) { delete reinterpret_cast<TableSource*>(ptr); }});
      return ts;

   } else {
      throw std::runtime_error("could not find relation");
   }
}

void lingodb::runtime::DataSource::preloadForGPUScan(ExecutionContext& executionContext, const std::string& description, const std::string& members) {
   auto dataSource = utility::deserializeFromHexString<ExternalDatasourceProperty>(description);
   auto maybeRelation = executionContext.getSession().getCatalog()->getTypedEntry<catalog::TableCatalogEntry>(dataSource.tableName);
   if (!maybeRelation) return;
   auto* table = dynamic_cast<LingoDBTable*>(&maybeRelation.value()->getTableStorage());
   if (!table) return;
   std::vector<size_t> colIds;
   for (std::string member : nlohmann::json::parse(members).get<nlohmann::json::array_t>()) {
      for (auto& mapping : dataSource.mapping) {
         if (mapping.memberName == member) {
            colIds.push_back(table->getColIndex(mapping.identifier));
         }
      }
   }
   // As on amd-gpu-tpcds, a scanned table is uploaded with all of its columns; the scan reads colIds.
   std::vector<size_t> allColIds(table->getNumColumns());
   std::iota(allColIds.begin(), allColIds.end(), 0);
   table->ensureColumnsOnGPU(executionContext, allColIds);
   table->getGPUProjection(executionContext, colIds);
}

void lingodb::runtime::DataSourceIteration::iterate(bool parallel, void (*forEachChunk)(lingodb::runtime::BatchView*, void*), void* context) {
   utility::Tracer::Trace trace(tableScan);
   dataSource->iterate(parallel, members, [context, forEachChunk](lingodb::runtime::BatchView* recordBatchInfo) {
      forEachChunk(recordBatchInfo, context);
   });
   trace.stop();
}

void lingodb::runtime::DataSourceIteration::iterateGPU(void (*forEachChunk)(runtime::BatchView*, int32_t, void*, int32_t, int32_t, void*), void* context, bool probes, int32_t warpBufferBytes) {
   utility::Tracer::Trace trace(tableScanGPU);
   dataSource->iterateGPU(false, true, members, probes, warpBufferBytes, [context, forEachChunk](runtime::BatchView* recordBatchInfo, int32_t numBatches, int32_t gridDimX, int32_t blockDimX, void* stream) {
      utility::Tracer::Trace traceKernel(tableScanGPUKernel);
      forEachChunk(recordBatchInfo, numBatches, context, gridDimX, blockDimX, stream);
   });
   trace.stop();
}
