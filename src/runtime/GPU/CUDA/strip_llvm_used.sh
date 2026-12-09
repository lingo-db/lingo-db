#!/usr/bin/env bash
# Strip the `llvm.used` / `llvm.compiler.used` appending globals from the linked
# device-runtime bitcode (RTDeviceFuncs.bc).
#
# The runtime interface functions (_mlir_ciface_*) are tagged __attribute__((used))
# so they survive the per-translation-unit clang -O3 device compile even though
# nothing in their own TU calls them (only the JIT-generated kernel does). After
# llvm-link merges every TU, that `used` pin is no longer wanted: when the MLIR
# ROCDL serializer links RTDeviceFuncs.bc into a kernel module and runs the AMDGPU
# pipeline, `used` forces ALL ~70 runtime functions to be code-generated into EVERY
# kernel -- even a trivial filter+sum that calls two of them -- which dominated JIT
# time (~5 s/query of AMDGPU isel+regalloc+lld on a 170 KB code object).
#
# Removing the `used` global lets the serializer's globalDCE drop every runtime
# function (and the device globals they pull in) a given query does not reference,
# shrinking a typical kernel to a handful of functions (~0.3 s codegen for Q6).
# The functions themselves stay DEFINED in the module -- only the pin is removed --
# so any function the kernel actually calls is retained by normal reachability.
#
# This step ALSO strips llvm.lifetime.start/end intrinsics. The device compiler is
# ROCm 7.2.4's clang (LLVM 22); the JIT/ROCDL serializer that consumes this bitcode
# is the system LLVM 20 lingodb links. LLVM 21 changed llvm.lifetime to a 1-arg
# (ptr-only) form, which LLVM 20's verifier rejects ("immarg operand has
# non-immediate parameter"); with the in-process verifier off, SROA then segfaults
# on the malformed intrinsic. -Xclang -disable-lifetime-markers suppresses the ones
# clang emits directly, but the -O3 inliner re-introduces them, so drop any that
# survive here. Lifetime markers are pure optimization hints -> safe to remove.
# (This round-trips through $OPT == ROCm's LLVM 22 opt, matching the producer.)
#
# Args: <opt> <in.bc> <out.bc>
set -euo pipefail
OPT="$1"; IN="$2"; OUT="$3"
TMP_LL="$(mktemp --suffix=.ll)"
TMP_STRIPPED="$(mktemp --suffix=.ll)"
trap 'rm -f "$TMP_LL" "$TMP_STRIPPED"' EXIT
"$OPT" -S "$IN" -o "$TMP_LL"
grep -vE '^@llvm\.(compiler\.)?used = |call void @llvm\.lifetime\.(start|end)\.|^declare void @llvm\.lifetime\.(start|end)\.' "$TMP_LL" > "$TMP_STRIPPED"
"$OPT" "$TMP_STRIPPED" -o "$OUT"
