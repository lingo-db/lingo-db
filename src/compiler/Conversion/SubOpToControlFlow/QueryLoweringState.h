// Lowering state shared by all execution steps of one query (execution group): what one step's
// lowering records for a later step's.
#pragma once
#include "GpuTarget.h"

namespace lingodb::compiler::subop_to_cf {

// Each step is lowered by its own SubOpRewriter; information that one step produces for a later
// one lives here. Created by the pass per execution group and destroyed with it (the MLIRContext
// is still alive then, so owned IR can be freed safely).
class QueryLoweringState {
   public:
   // Table scans that run on the GPU, as (data source description, scanned members as a JSON
   // array) -- the arguments the scan passes to the runtime. The pass publishes them on the module
   // (subop::gpuTableScansAttrName) so the columns can be uploaded before the clock starts.
   // GetExternalTableLowering records each table's description under its lowered data source.
   llvm::DenseMap<mlir::Value, std::string> tableDescriptions;
   std::vector<std::pair<std::string, std::string>> gpuTableScans;
};
} // namespace lingodb::compiler::subop_to_cf
