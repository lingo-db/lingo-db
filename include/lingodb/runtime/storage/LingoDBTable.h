#ifndef LINGODB_RUNTIME_STORAGE_LINGODBTABLE_H
#define LINGODB_RUNTIME_STORAGE_LINGODBTABLE_H

#include "TableStorage.h"
#include "lingodb/catalog/TableCatalogEntry.h"

#include <map>
#include <memory>
#include <mutex>
#include <vector>
namespace arrow {
class Schema;
} // namespace arrow
namespace lingodb::runtime {
class ExecutionContext;
} // namespace lingodb::runtime
namespace lingodb::runtime {
class LingoDBTable : public TableStorage {
   public:
   struct GPUCachePublic {
      // device pointers (host-visible) to arrays used by kernels
      uint8_t** buffersGPUPtr = nullptr; // device allocation that contains array of device pointers
      ArrayView* arrayViewsGPU = nullptr; // device allocation for ArrayView structures
      const ArrayView** arrayViewsGpuPtr = nullptr; // device allocation for array of pointers to ArrayView
      BatchView* batchViewsGpuPtr = nullptr; // device allocation for BatchView structures
      // Host mirror of the device array behind buffersGPUPtr: one device pointer per Arrow buffer,
      // ordered [chunk][column][buffer]. A column's data buffers stay null until a scan needs the
      // column (ensureColumnsOnGPU); columnBufferStart[chunk * nColumns + column] is the index of
      // its first buffer.
      std::vector<uint8_t*> buffers;
      std::vector<size_t> columnBufferStart;
      // Per column: the DeviceMemoryManager query in which its buffers were last fetched (0 = never).
      // The buffers are only guaranteed to stay on the device for that query.
      std::vector<uint64_t> columnFetchedInQuery;
      // The DeviceMemoryManager query that allocated the device metadata arrays.
      uint64_t createdInQuery = 0;
      size_t nBuffers = 0;
      size_t nColumns = 0;
      size_t nBatchViews = 0;

      // Per-projection device metadata, memoized across scans.
      //
      // The two arrays a GPU scan hands to its kernel -- the ArrayView* array for the projected
      // columns and the BatchView array indexing into it -- depend only on (table, column set).
      // They were nevertheless rebuilt on the host, re-uploaded with two moveToDevice copies and a
      // blocking syncStream, and freed again on EVERY scan of EVERY query (~0.1 ms per lineorder
      // scan at SF10, since the cost is proportional to the batch count). Memoize them here instead;
      // they live as long as the rest of the GPU cache and are released by freeGPUCache().
      struct Projection {
         const ArrayView** arrayViewsGpuPtr = nullptr;
         BatchView* batchViewsGpuPtr = nullptr;
      };
      std::mutex mutex; // guards everything in this cache
      std::map<std::vector<size_t>, Projection> projections;
   };

   class TableChunk {
      std::shared_ptr<arrow::RecordBatch> internalData;
      size_t startRowId;
      size_t numRows;
      std::vector<const void*> buffers;
      std::vector<ArrayView> columnInfo;

      public:
      TableChunk(std::shared_ptr<arrow::RecordBatch> data, size_t startRowId);

      const std::shared_ptr<arrow::RecordBatch>& data() const {
         return internalData;
      }
      const ArrayView* getArrayView(size_t colId) const {
         return &columnInfo[colId];
      }
      size_t getNumRows() const {
         return numRows;
      }
      friend class LingoDBTable;
   };

   private:
   std::unique_ptr<GPUCachePublic> gpuCache;
   bool persist;
   std::string fileName;
   std::string dbDir;
   catalog::Sample sample;
   std::shared_ptr<arrow::Schema> schema;
   std::vector<TableChunk> tableData;

   struct TransparentStringHasher : std::hash<std::string>, std::hash<std::string_view> {
      using is_transparent = void;
      using std::hash<std::string>::operator();
      using std::hash<std::string_view>::operator();
   };
   using ColumnStatisticsMap = std::unordered_map<std::string, catalog::ColumnStatistics, TransparentStringHasher, std::equal_to<>>;
   ColumnStatisticsMap columnStatistics;
   size_t numRows;
   bool loaded = false;
   //todo: somehow we must be aware of the indices that are built on this table, and update them...
   public:
   LingoDBTable(std::string fileName, std::shared_ptr<arrow::Schema> schema);
   LingoDBTable(std::string fileName, std::shared_ptr<arrow::Schema> schema, size_t numRows, catalog::Sample sample, ColumnStatisticsMap columnStatistics) : persist(false), fileName(std::move(fileName)), sample(std::move(sample)), schema(std::move(schema)), columnStatistics(std::move(columnStatistics)), numRows(numRows) {}
   void setPersist(bool persist) {
      this->persist = persist;
      if (persist) {
         flush();
      }
   }
   size_t nextRowId() override {
      return numRows;
   }
   size_t getColIndex(std::string colName);
   std::unique_ptr<scheduler::Task> createScanTask(const ScanConfig& scanConfig) override;
   const catalog::Sample& getSample() const {
      return sample;
   }
   const catalog::ColumnStatistics& getColumnStatistics(std::string_view column) const;
   size_t getNumRows() const {
      return numRows;
   }
   ~LingoDBTable() = default;

   //flushes the data to disk
   void flush();
   //ensures that the data is loaded
   void ensureLoaded();
   virtual void setDBDir(std::string dbDir) {
      this->dbDir = dbDir;
   };

   void serialize(lingodb::utility::Serializer& serializer) const;
   static std::unique_ptr<LingoDBTable> deserialize(lingodb::utility::Deserializer& deserializer);
   void append(const std::vector<std::shared_ptr<arrow::RecordBatch>>& toAppend) override;
   void append(const std::shared_ptr<arrow::Table>& toAppend) override;
   static std::unique_ptr<LingoDBTable> create(const catalog::CreateTableDef& def);
   std::pair<const TableChunk*, size_t> getByRowId(size_t rowId) const;
   auto& rawData() const {
      return tableData;
   }

   std::shared_ptr<arrow::DataType> getColumnStorageType(std::string_view columnName) const override;

   // Makes the given columns scannable on the GPU: uploads the table's scan metadata once, and
   // the columns' data unless the running query already fetched it. Columns of earlier queries are
   // evicted when the device fills up.
   void ensureColumnsOnGPU(ExecutionContext& ctx, const std::vector<size_t>& colIds);
   // Device BatchView array (one entry per table chunk) for a scan of colIds; built and uploaded
   // on first use, then memoized. The columns must be on the GPU (ensureColumnsOnGPU).
   const GPUCachePublic::Projection& getGPUProjection(ExecutionContext& ctx, const std::vector<size_t>& colIds);
   bool isPreloadedToGPU() const { return (bool) gpuCache; }
   const GPUCachePublic* getGPUCache() const { return gpuCache.get(); }
   GPUCachePublic* getGPUCacheMutable() { return gpuCache.get(); }
   size_t getNumColumns() const;
   void freeGPUCache();
};
} // namespace lingodb::runtime

#endif //LINGODB_RUNTIME_STORAGE_LINGODBTABLE_H
