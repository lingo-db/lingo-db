#ifndef LINGODB_COMPILER_DIALECT_SUBOPERATOR_SUBOPERATOROPSTYPES_H
#define LINGODB_COMPILER_DIALECT_SUBOPERATOR_SUBOPERATOROPSTYPES_H

#include "lingodb/compiler/Dialect/SubOperator/SubOperatorOpsAttributes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"

// KernelLocalType carries a KernelLocalityLvl enum parameter; make the enum visible
// before the generated type classes that reference it. The .inc has no include guard,
// so use a shared macro guard (also used in SubOperatorOps.h).
#ifndef LINGODB_SUBOP_ENUMS_INCLUDED
#define LINGODB_SUBOP_ENUMS_INCLUDED
#include "lingodb/compiler/Dialect/SubOperator/SubOperatorOpsEnums.h.inc"
#endif

#include "lingodb/compiler/Dialect/SubOperator/SubOperatorOpsTypeInterfaces.h.inc"

#define GET_TYPEDEF_CLASSES
#include "lingodb/compiler/Dialect/SubOperator/SubOperatorOpsTypes.h.inc"

#endif //LINGODB_COMPILER_DIALECT_SUBOPERATOR_SUBOPERATOROPSTYPES_H
