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
};
} // namespace lingodb::compiler::subop_to_cf
