#ifndef LINGODB_COMPILER_DIALECT_RELALG_PLANNEROPTIONS_H
#define LINGODB_COMPILER_DIALECT_RELALG_PLANNEROPTIONS_H

namespace lingodb::compiler::dialect::relalg {
// What the planner produces for the backend that runs the query. The defaults are the plans of the
// CPU backends; the execution config sets the options (execution::createQueryExecutionConfig).
struct PlannerOptions {
   // An aggregation over a hash join on the grouping keys may become a GroupJoin.
   bool groupJoins = true;
   // A GroupJoin computes its any/min/max aggregates over a build-side column on the build side,
   // from the one build row of the group, instead of on every probe row.
   bool buildSideGroupJoinAggregates = false;
   // A selection on a base table may become a restriction that the table scan applies.
   bool baseTableRestrictions = true;
   // A join may probe a table's persistent hash index (index-nested-loop join).
   bool indexJoins = true;
   // Joins whose build keys are duplicate-free are marked `buildKeyUnique` (StampSingleMatch): every
   // probe has at most one match.
   bool markSingleMatchJoins = false;
   // Inner hash joins whose build side is estimated much smaller than their probe side (most probes
   // miss) are marked `subop_selective_probe` in the lowering to SubOp.
   bool markSelectiveProbes = false;
};
} // namespace lingodb::compiler::dialect::relalg
#endif //LINGODB_COMPILER_DIALECT_RELALG_PLANNEROPTIONS_H
