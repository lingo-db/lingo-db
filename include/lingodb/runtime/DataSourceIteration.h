#ifndef LINGODB_RUNTIME_DATASOURCEITERATION_H
#define LINGODB_RUNTIME_DATASOURCEITERATION_H
#include "ArrowTable.h"
#include "ArrowView.h"
#include "lingodb/runtime/ExecutionContext.h"
#include "lingodb/runtime/helpers.h"
namespace lingodb::runtime {
class DataSource {
   public:
   virtual void iterate(bool parallel, std::vector<std::string> members, const std::function<void(BatchView*)>& cb) = 0;
   // `probes` and `warpBufferBytes` describe the scan kernel for the launch geometry
   // (DeviceMemoryManager::getScanLaunchGeometry).
   virtual void iterateGPU(bool parallel, bool gpu, std::vector<std::string> members, bool probes, int32_t warpBufferBytes, const std::function<void(runtime::BatchView*, int32_t, int32_t, int32_t, void*)>& cb) = 0;
   virtual ~DataSource() {}
   static DataSource* get(runtime::VarLen32 description);
   // Uploads what a GPU scan of `members` (a JSON array, as passed to DataSourceIteration::init)
   // over the data source `description` reads, so that the scan itself finds everything on the
   // device. Not called from generated code: it runs before the timed execution.
   static void preloadForGPUScan(ExecutionContext& executionContext, const std::string& description, const std::string& members);
   //static DataSource* getFromTable(ArrowTable* arrowTable, runtime::VarLen32 mappingVal,runtime::VarLen32 columnArray);
};
class DataSourceIteration {
   std::shared_ptr<arrow::RecordBatch> currChunk;
   DataSource* dataSource;
   std::vector<std::string> members;

   public:
   DataSourceIteration(DataSource* dataSource, const std::vector<std::string>& members);

   static DataSourceIteration* init(DataSource* dataSource, runtime::VarLen32 members);
   static void end(DataSourceIteration*);
   void iterate(bool parallel, void (*forEachChunk)(BatchView*, void*), void*);
   void iterateGPU(void (*forEachChunk)(runtime::BatchView*, int32_t, void*, int32_t, int32_t, void*), void*, bool probes, int32_t warpBufferBytes); //batch*,numBatches,context*,gridDimX,blockDimX,stream*
};
} // end namespace lingodb::runtime
#endif // LINGODB_RUNTIME_DATASOURCEITERATION_H
