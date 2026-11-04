#include <lingodb/execution/MetalCBackend.h>

#include "lingodb/execution/BackendPasses.h"
#include "lingodb/execution/CBackend.h"
#include "lingodb/execution/Error.h"
#include "lingodb/runtime/ExecutionContext.h"
#include "lingodb/runtime/GPU/METAL/MetalMemoryManager.h"
#include "lingodb/runtime/Session.h"
#include "lingodb/utility/Setting.h"

#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/IR/Builders.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <regex>
#include <spawn.h>

#include "dlfcn.h"
#include "unistd.h"

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

namespace {
lingodb::utility::GlobalSetting<std::string> cBackendCompilerDriver("system.compilation.metal_c_backend_compiler_driver", "c++");

class MetalCBackend : public lingodb::execution::ExecutionBackend {
   void execute(mlir::ModuleOp& moduleOp, lingodb::runtime::ExecutionContext* executionContext) override {
      auto& metalManager = static_cast<lingodb::runtime::MetalMemoryManager&>(executionContext->getGPUMemManager());
      std::string translatedModule;
      std::string translatedModuleDevice;
      llvm::raw_string_ostream sstream(translatedModule);
      llvm::raw_string_ostream sstreamDevice(translatedModuleDevice);

      if (lingodb::execution::emitMetalC(moduleOp.getOperation(), sstream, sstreamDevice, false, false).failed()) {
         error.emit() << "Can not translate module to c++";
         return;
      }
      std::regex r("void main\\(\\) \\{");
      auto currPath = std::filesystem::current_path().string();

      translatedModule = std::regex_replace(translatedModule, r, "extern \"C\" void mainFunc() {");

      std::ofstream outputFile(currPath + "/mlir-c-module.cpp");

      lingodb::execution::writeMetalHostPreamble(outputFile);
      outputFile << translatedModule << std::endl;
      outputFile.close();

      // ── Compile Metal device code ──────────────────────────────────────────
      std::ofstream deviceFile(currPath + "/mlir-c-module.metal");
      lingodb::execution::writeMetalDevicePreamble(deviceFile);
      deviceFile << translatedModuleDevice << std::endl;
      deviceFile.close();

      {
         std::string metalCompileCmd = "xcrun -sdk macosx metal -c -I " + std::string(SOURCE_DIR) + "/include " + currPath + "/mlir-c-module.metal -o " + currPath + "/mlir-c-module.air 2>&1";
         auto* pMetalPipe = ::popen(metalCompileCmd.c_str(), "r");
         std::string metalResult;
         if (pMetalPipe) {
            std::array<char, 256> buf;
            while (!std::feof(pMetalPipe)) {
               auto n = std::fread(buf.data(), 1, buf.size(), pMetalPipe);
               metalResult.append(buf.data(), n);
            }
            auto rc = ::pclose(pMetalPipe);
            if (WEXITSTATUS(rc)) {
               error.emit() << "Could not compile Metal device code:\n"
                            << metalResult;
               return;
            }
         }
      }

      {
         std::string metalLibCmd = "xcrun -sdk macosx metallib " + currPath + "/mlir-c-module.air";
         for (const auto& entry : std::filesystem::directory_iterator(METAL_RUNTIME_AIR_DIR)) {
            if (entry.path().extension() == ".air")
               metalLibCmd += " " + entry.path().string();
         }
         metalLibCmd += " -o " + currPath + "/query.metallib 2>&1";
         auto* pLibPipe = ::popen(metalLibCmd.c_str(), "r");
         std::string libResult;
         if (pLibPipe) {
            std::array<char, 256> buf;
            while (!std::feof(pLibPipe)) {
               auto n = std::fread(buf.data(), 1, buf.size(), pLibPipe);
               libResult.append(buf.data(), n);
            }
            auto rc = ::pclose(pLibPipe);
            if (WEXITSTATUS(rc)) {
               error.emit() << "Could not link Metal library:\n"
                            << libResult;
               return;
            }
         }
      }

      metalManager.loadLibrary((currPath + "/query.metallib").c_str());

      // ── Compile host C++ ───────────────────────────────────────────────────
      usleep(20000);

#ifdef __APPLE__
      std::string cmd = cBackendCompilerDriver.getValue() + std::string(" -march=native -shared -O0 -g -gdwarf-4 -fPIC -Wl,-export_dynamic -x c++ -std=c++20 -Wno-invalid-partial-specialization -Wno-invalid-specialization -I ") + std::string(SOURCE_DIR) + "/include " + currPath + "/mlir-c-module.cpp -o " + currPath + "/c-backend.so";
#else
      std::string cmd = cBackendCompilerDriver.getValue() + std::string(" -march=native -shared -O0 -g -gdwarf-4 -fPIC -Wl,--export-dynamic -x c++ -std=c++20 -I ") + std::string(SOURCE_DIR) + "/include " + currPath + "/mlir-c-module.cpp -o " + currPath + "/c-backend.so";
#endif

      auto* pPipe = ::popen(cmd.c_str(), "r");
      if (pPipe == nullptr) {
         error.emit() << "Could not compile query module statically (Pipe could not be opened)";
         return;
      }
      std::array<char, 256> buffer;
      std::string result;
      while (not std::feof(pPipe)) {
         auto bytes = std::fread(buffer.data(), 1, buffer.size(), pPipe);
         result.append(buffer.data(), bytes);
      }
      auto rc = ::pclose(pPipe);
      if (WEXITSTATUS(rc)) {
         error.emit() << "Could not compile query module statically (Pipe could not be closed)";
         return;
      }
      void* handle = dlopen(std::string(currPath + "/c-backend.so").c_str(), RTLD_LAZY);
      const char* dlsymError = dlerror();
      if (dlsymError) {
         error.emit() << "Can not open static library: " << std::string(dlsymError) << "\nerror:" << result << std::endl;
         return;
      }
      auto mainFunc = reinterpret_cast<lingodb::execution::mainFnType>(dlsym(handle, "mainFunc"));
      dlsymError = dlerror();
      if (dlsymError) {
         dlclose(handle);
         error.emit() << "Could not load symbol for main function: " << std::string(dlsymError);
         return;
      }
      metalManager.warmUpDevice();
      metalManager.startGpuCapture();
      auto executionStart = std::chrono::high_resolution_clock::now();
      mainFunc();
      auto executionEnd = std::chrono::high_resolution_clock::now();
      metalManager.stopGpuCapture();
      timing["executionTime"] = std::chrono::duration_cast<std::chrono::microseconds>(executionEnd - executionStart).count() / 1000.0;
      dlclose(handle);
   }
};
} // namespace

// Shared Metal device-code preamble (helper types/shims the emitted MSL relies on).
void lingodb::execution::writeMetalDevicePreamble(std::ostream& deviceFile) {
   deviceFile << "#include <metal_stdlib>\n"
                 "#include <metal_compute>\n"
                 "#include <metal_atomic>\n"
                 "#include <metal_simdgroup>\n"
                 // runtime::VarLen32 / runtime::Buffer — shared with the precompiled
                 // runtime .metal files (StringFuncs.metal etc.); the JIT compile runs
                 // with -I <repo>/include (see metalCompileCmd above).
                 "#include \"lingodb/runtime/GPU/METAL/DeviceRuntimeTypes.h\"\n"
                 "using namespace metal;\n"
                 // Defined in StringFuncs.metal; called inline by util.varlen_hash
                 // emissions (long strings only — the <13-byte cheap-hash path is inline).
                 "int64_t hashVarLenData(runtime::VarLen32);\n"
                 // Defined in RTDeviceFuncsIface.metal; the kernel prologue's util.alloca
                 // scratch carve calls this (MSL has no alloca).
                 "device int8_t* _mlir_ciface_deviceHeapAlloc(device int8_t*, int64_t);\n"
                 // Two's-complement i128 for MSL (no __int128). Layout {lo,hi} little-endian
                 // matches Arrow decimal128 and the host's native __int128, so 16-byte values
                 // round-trip bit-exactly through column buffers and the GpuColumnBuilder.
                 // Full carry/borrow/sign semantics: decimal aggregates like
                 // sum(lo_revenue - lo_supplycost) go negative per-row, and a hi word that
                 // isn't sign-extended decodes as garbage once Arrow reads the 16 bytes.
                 "struct alignas(16) Int128Metal {\n"
                 "    long lo;\n"
                 "    long hi;\n"
                 "    Int128Metal() : lo(0), hi(0) {}\n"
                 "    Int128Metal(long v) : lo(v), hi(v < 0 ? -1 : 0) {}\n"
                 "    Int128Metal(int v) : lo((long)v), hi(v < 0 ? -1 : 0) {}\n"
                 "    Int128Metal(long l, long h) : lo(l), hi(h) {}\n"
                 "    operator long() const {return lo; }\n"
                 "};\n"
                 "inline Int128Metal int128_add(Int128Metal a, Int128Metal b) {\n"
                 "    Int128Metal r;\n"
                 "    ulong lo = (ulong)a.lo + (ulong)b.lo;\n"
                 "    r.lo = (long)lo;\n"
                 "    r.hi = a.hi + b.hi + (lo < (ulong)a.lo ? 1 : 0);\n"
                 "    return r;\n"
                 "}\n"
                 "inline Int128Metal int128_sub(Int128Metal a, Int128Metal b) {\n"
                 "    Int128Metal r;\n"
                 "    ulong al = (ulong)a.lo, bl = (ulong)b.lo;\n"
                 "    r.lo = (long)(al - bl);\n"
                 "    r.hi = a.hi - b.hi - (al < bl ? 1 : 0);\n"
                 "    return r;\n"
                 "}\n"
                 // 64x64->high-64 by 32-bit limbs (avoids relying on metal::mulhi for 64-bit).
                 "inline ulong int128_umulhi64(ulong a, ulong b) {\n"
                 "    ulong a0 = a & 0xFFFFFFFFul, a1 = a >> 32;\n"
                 "    ulong b0 = b & 0xFFFFFFFFul, b1 = b >> 32;\n"
                 "    ulong p01 = a0 * b1, p10 = a1 * b0;\n"
                 "    ulong mid = ((a0 * b0) >> 32) + (p01 & 0xFFFFFFFFul) + (p10 & 0xFFFFFFFFul);\n"
                 "    return a1 * b1 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);\n"
                 "}\n"
                 // Truncated 128-bit product; two's complement makes the signed case fall out
                 // of the unsigned one once the cross terms with the hi words are added.
                 "inline Int128Metal int128_mul(Int128Metal a, Int128Metal b) {\n"
                 "    ulong al = (ulong)a.lo, bl = (ulong)b.lo;\n"
                 "    Int128Metal r;\n"
                 "    r.lo = (long)(al * bl);\n"
                 "    r.hi = (long)(int128_umulhi64(al, bl) + (ulong)a.hi * bl + al * (ulong)b.hi);\n"
                 "    return r;\n"
                 "}\n"
                 "inline Int128Metal operator+(Int128Metal a, Int128Metal b) { return int128_add(a, b); }\n"
                 "inline Int128Metal operator-(Int128Metal a, Int128Metal b) { return int128_sub(a, b); }\n"
                 "inline Int128Metal operator*(Int128Metal a, Int128Metal b) { return int128_mul(a, b); }\n"
                 "inline Int128Metal operator*(Int128Metal a, long b)        { return int128_mul(a, Int128Metal(b)); }\n"
                 "inline Int128Metal operator*(Int128Metal a, int b)         { return int128_mul(a, Int128Metal(b)); }\n"
                 "inline bool operator==(Int128Metal a, Int128Metal b) { return a.lo == b.lo && a.hi == b.hi; }\n"
                 "inline bool operator!=(Int128Metal a, Int128Metal b) { return !(a == b); }\n"
                 // Mixed int/long comparisons+add: without these, `i128 <op> 0` is ambiguous
                 // between the Int128 overload (rhs int->Int128Metal) and the built-in
                 // long <op> int (lhs via operator long()), which silently truncates.
                 "inline bool operator==(Int128Metal a, long b) { return a == Int128Metal(b); }\n"
                 "inline bool operator!=(Int128Metal a, long b) { return a != Int128Metal(b); }\n"
                 "inline bool operator==(Int128Metal a, int b)  { return a == Int128Metal(b); }\n"
                 "inline bool operator!=(Int128Metal a, int b)  { return a != Int128Metal(b); }\n"
                 "inline Int128Metal operator+(Int128Metal a, long b) { return int128_add(a, Int128Metal(b)); }\n"
                 "inline Int128Metal operator+(Int128Metal a, int b)  { return int128_add(a, Int128Metal(b)); }\n"
                 "inline Int128Metal operator-(Int128Metal a, long b) { return int128_sub(a, Int128Metal(b)); }\n"
                 "inline Int128Metal operator-(Int128Metal a, int b)  { return int128_sub(a, Int128Metal(b)); }\n"
                 "inline bool operator<(Int128Metal a, Int128Metal b)  { return a.hi != b.hi ? a.hi < b.hi : (ulong)a.lo < (ulong)b.lo; }\n"
                 "inline bool operator<=(Int128Metal a, Int128Metal b) { return a.hi != b.hi ? a.hi < b.hi : (ulong)a.lo <= (ulong)b.lo; }\n"
                 "inline bool operator>(Int128Metal a, Int128Metal b)  { return b < a; }\n"
                 "inline bool operator>=(Int128Metal a, Int128Metal b) { return b <= a; }\n"
                 "inline bool operator<(Int128Metal a, long b)  { return a < Int128Metal(b); }\n"
                 "inline bool operator<=(Int128Metal a, long b) { return a <= Int128Metal(b); }\n"
                 "inline bool operator>(Int128Metal a, long b)  { return a > Int128Metal(b); }\n"
                 "inline bool operator>=(Int128Metal a, long b) { return a >= Int128Metal(b); }\n"
                 "inline bool operator<(Int128Metal a, int b)   { return a < Int128Metal(b); }\n"
                 "inline bool operator<=(Int128Metal a, int b)  { return a <= Int128Metal(b); }\n"
                 "inline bool operator>(Int128Metal a, int b)   { return a > Int128Metal(b); }\n"
                 "inline bool operator>=(Int128Metal a, int b)  { return a >= Int128Metal(b); }\n"
                 "inline device Int128Metal& operator+=(device Int128Metal& a, device const Int128Metal& b) {\n"
                 "    Int128Metal r = int128_add(a, b); a.lo = r.lo; a.hi = r.hi; return a;\n"
                 "}\n"
                 "inline thread Int128Metal& operator+=(thread Int128Metal& a, thread const Int128Metal& b) {\n"
                 "    Int128Metal r = int128_add(a, b); a.lo = r.lo; a.hi = r.hi; return a;\n"
                 "}\n"
                 "inline thread Int128Metal& operator+=(thread Int128Metal& a, Int128Metal b) {\n"
                 "    Int128Metal r = int128_add(a, b); a.lo = r.lo; a.hi = r.hi; return a;\n"
                 "}\n"
                 // Unsigned 128-bit view: the make_unsigned-based emissions (shrui, remui,
                 // unsigned compares) static_cast an Int128Metal to this. Converts back to
                 // Int128Metal implicitly so the result assigns to i128-typed locals.
                 "struct alignas(16) UInt128Metal {\n"
                 "    ulong lo;\n"
                 "    ulong hi;\n"
                 "    UInt128Metal() : lo(0), hi(0) {}\n"
                 "    UInt128Metal(ulong l, ulong h) : lo(l), hi(h) {}\n"
                 "    UInt128Metal(Int128Metal v) : lo((ulong)v.lo), hi((ulong)v.hi) {}\n"
                 "    operator Int128Metal() const { Int128Metal r; r.lo = (long)lo; r.hi = (long)hi; return r; }\n"
                 "};\n"
                 "inline bool operator<(UInt128Metal a, UInt128Metal b)  { return a.hi != b.hi ? a.hi < b.hi : a.lo < b.lo; }\n"
                 "inline bool operator<=(UInt128Metal a, UInt128Metal b) { return a.hi != b.hi ? a.hi < b.hi : a.lo <= b.lo; }\n"
                 "inline bool operator>(UInt128Metal a, UInt128Metal b)  { return b < a; }\n"
                 "inline bool operator>=(UInt128Metal a, UInt128Metal b) { return b <= a; }\n"
                 "inline UInt128Metal uint128_sub(UInt128Metal a, UInt128Metal b) {\n"
                 "    return UInt128Metal(a.lo - b.lo, a.hi - b.hi - (a.lo < b.lo ? 1 : 0));\n"
                 "}\n"
                 "inline UInt128Metal uint128_shl(UInt128Metal a, uint s) {\n"
                 "    if (s == 0) return a;\n"
                 "    if (s >= 128) return UInt128Metal(0, 0);\n"
                 "    if (s >= 64) return UInt128Metal(0, a.lo << (s - 64));\n"
                 "    return UInt128Metal(a.lo << s, (a.hi << s) | (a.lo >> (64 - s)));\n"
                 "}\n"
                 "inline UInt128Metal uint128_shr(UInt128Metal a, uint s) {\n"
                 "    if (s == 0) return a;\n"
                 "    if (s >= 128) return UInt128Metal(0, 0);\n"
                 "    if (s >= 64) return UInt128Metal(a.hi >> (s - 64), 0);\n"
                 "    return UInt128Metal((a.lo >> s) | (a.hi << (64 - s)), a.hi >> s);\n"
                 "}\n"
                 // Bitwise shift-subtract long division (128 iterations). Rare (decimal
                 // division/avg finalize, not per-row hot paths), so simplicity over speed.
                 // Division by zero yields q=r=0 instead of trapping the GPU.
                 "inline void uint128_udivmod(UInt128Metal a, UInt128Metal b, thread UInt128Metal& q, thread UInt128Metal& r) {\n"
                 "    q = UInt128Metal(0, 0); r = UInt128Metal(0, 0);\n"
                 "    if ((b.lo | b.hi) == 0) return;\n"
                 "    for (int i = 127; i >= 0; i--) {\n"
                 "        r = uint128_shl(r, 1);\n"
                 "        r.lo |= (i >= 64) ? ((a.hi >> (i - 64)) & 1ul) : ((a.lo >> i) & 1ul);\n"
                 "        if (!(r < b)) {\n"
                 "            r = uint128_sub(r, b);\n"
                 "            if (i >= 64) q.hi |= 1ul << (i - 64); else q.lo |= 1ul << i;\n"
                 "        }\n"
                 "    }\n"
                 "}\n"
                 "inline Int128Metal int128_neg(Int128Metal a) { return int128_sub(Int128Metal(0), a); }\n"
                 // C/LLVM semantics: quotient truncates toward zero, remainder keeps the
                 // dividend's sign.
                 "inline Int128Metal int128_div(Int128Metal a, Int128Metal b) {\n"
                 "    bool an = a.hi < 0, bn = b.hi < 0;\n"
                 "    UInt128Metal q, r;\n"
                 "    uint128_udivmod(UInt128Metal(an ? int128_neg(a) : a), UInt128Metal(bn ? int128_neg(b) : b), q, r);\n"
                 "    Int128Metal sq = q;\n"
                 "    return (an != bn) ? int128_neg(sq) : sq;\n"
                 "}\n"
                 "inline Int128Metal int128_rem(Int128Metal a, Int128Metal b) {\n"
                 "    bool an = a.hi < 0, bn = b.hi < 0;\n"
                 "    UInt128Metal q, r;\n"
                 "    uint128_udivmod(UInt128Metal(an ? int128_neg(a) : a), UInt128Metal(bn ? int128_neg(b) : b), q, r);\n"
                 "    Int128Metal sr = r;\n"
                 "    return an ? int128_neg(sr) : sr;\n"
                 "}\n"
                 "inline Int128Metal operator/(Int128Metal a, Int128Metal b) { return int128_div(a, b); }\n"
                 "inline Int128Metal operator/(Int128Metal a, long b)        { return int128_div(a, Int128Metal(b)); }\n"
                 "inline Int128Metal operator/(Int128Metal a, int b)         { return int128_div(a, Int128Metal(b)); }\n"
                 "inline Int128Metal operator%(Int128Metal a, Int128Metal b) { return int128_rem(a, b); }\n"
                 "inline Int128Metal operator%(Int128Metal a, long b)        { return int128_rem(a, Int128Metal(b)); }\n"
                 "inline Int128Metal operator%(Int128Metal a, int b)         { return int128_rem(a, Int128Metal(b)); }\n"
                 "inline UInt128Metal operator/(UInt128Metal a, UInt128Metal b) { UInt128Metal q, r; uint128_udivmod(a, b, q, r); return q; }\n"
                 "inline UInt128Metal operator%(UInt128Metal a, UInt128Metal b) { UInt128Metal q, r; uint128_udivmod(a, b, q, r); return r; }\n"
                 // Shifts. MLIR types both operands i128, so the amount may arrive as an
                 // Int128Metal (its low word carries the count); int/long/uint also occur.
                 "inline Int128Metal int128_ashr(Int128Metal a, uint s) {\n"
                 "    if (s == 0) return a;\n"
                 "    long fill = a.hi < 0 ? -1l : 0l;\n"
                 "    Int128Metal r;\n"
                 "    if (s >= 128) { r.lo = fill; r.hi = fill; return r; }\n"
                 "    if (s >= 64) { r.lo = a.hi >> (s - 64); r.hi = fill; return r; }\n"
                 "    r.lo = (long)(((ulong)a.lo >> s) | ((ulong)a.hi << (64 - s)));\n"
                 "    r.hi = a.hi >> s;\n"
                 "    return r;\n"
                 "}\n"
                 "inline Int128Metal operator<<(Int128Metal a, Int128Metal s)  { return uint128_shl(UInt128Metal(a), (uint)s.lo); }\n"
                 "inline Int128Metal operator<<(Int128Metal a, long s)         { return uint128_shl(UInt128Metal(a), (uint)s); }\n"
                 "inline Int128Metal operator<<(Int128Metal a, int s)          { return uint128_shl(UInt128Metal(a), (uint)s); }\n"
                 "inline Int128Metal operator>>(Int128Metal a, Int128Metal s)  { return int128_ashr(a, (uint)s.lo); }\n"
                 "inline Int128Metal operator>>(Int128Metal a, long s)         { return int128_ashr(a, (uint)s); }\n"
                 "inline Int128Metal operator>>(Int128Metal a, int s)          { return int128_ashr(a, (uint)s); }\n"
                 "inline UInt128Metal operator>>(UInt128Metal a, Int128Metal s) { return uint128_shr(a, (uint)s.lo); }\n"
                 "inline UInt128Metal operator>>(UInt128Metal a, UInt128Metal s){ return uint128_shr(a, (uint)s.lo); }\n"
                 "inline UInt128Metal operator>>(UInt128Metal a, long s)        { return uint128_shr(a, (uint)s); }\n"
                 "inline UInt128Metal operator>>(UInt128Metal a, int s)         { return uint128_shr(a, (uint)s); }\n"
                 "inline UInt128Metal operator<<(UInt128Metal a, Int128Metal s) { return uint128_shl(a, (uint)s.lo); }\n"
                 "inline UInt128Metal operator<<(UInt128Metal a, long s)        { return uint128_shl(a, (uint)s); }\n"
                 "inline UInt128Metal operator<<(UInt128Metal a, int s)         { return uint128_shl(a, (uint)s); }\n"
                 "namespace std {\n"
                 // The emitted sorted-view scan divides by std::max(1ul, sizeof(T)).
                 "   template<typename T> constexpr T max(T a, T b) { return a > b ? a : b; }\n"
                 "   template<typename T> struct add_pointer { using type = device T*; };\n"
                 "   template<typename Ret, typename... Args>\n"
                 "   struct add_pointer<Ret(Args...)> { using type = Ret(*)(Args...); };\n"
                 "   template<typename T> struct make_unsigned {};\n"
                 "   template<> struct make_unsigned<int8_t>  { typedef uint8_t  type; };\n"
                 "   template<> struct make_unsigned<int16_t> { typedef uint16_t type; };\n"
                 "   template<> struct make_unsigned<int32_t> { typedef uint32_t type; };\n"
                 "   template<> struct make_unsigned<int64_t> { typedef uint64_t type; };\n"
                 "   template<> struct make_unsigned<size_t>  { typedef size_t   type; };\n"
                 "   template<> struct make_unsigned<Int128Metal> { typedef UInt128Metal type; };\n"
                 // Newer metal frontends (Xcode 27+) make decltype of a local yield
                 // `thread T`; strip it (MSL forbids inheritance, so re-export the typedef).
                 "   template<typename T> struct make_unsigned<thread T> { typedef typename make_unsigned<T>::type type; };\n"
                 "}\n"
                 // Software double for f64 (MetalCEmitter maps f64 to SoftF64 in device code).
                 "#include \"lingodb/runtime/GPU/METAL/SoftF64.h\"\n"
                 // FloatRuntime::sqrt on SoftF64 (same redeclaration trick as decimalRuntime_round).
                 "SoftF64 _mlir_ciface_floatRuntime_sqrt(SoftF64 x) { return softSqrt(x); }\n"
                 // DecimalRuntime::round lives here rather than in the AIR runtime because it needs
                 // the Int128Metal division above; the emitted `extern` decl is a redeclaration.
                 // Mirrors CUDA MathFuncs.cu (half away from zero on the scaled integer).
                 "Int128Metal _mlir_ciface_decimalRuntime_round(Int128Metal value, int64_t digits, int64_t scale) {\n"
                 "   if (digits >= scale) return value;\n"
                 "   long shift = 1;\n"
                 "   for (int64_t i = 0; i < scale - digits; i++) shift *= 10;\n"
                 "   Int128Metal divided = value / shift;\n"
                 "   Int128Metal remainder = value % shift;\n"
                 "   if (value > 0l) {\n"
                 "      if (remainder > shift / 2) divided = divided + 1l;\n"
                 "   } else if (Int128Metal(0l) - remainder > shift / 2) {\n"
                 "      divided = divided - 1l;\n"
                 "   }\n"
                 "   return divided * shift;\n"
                 "}\n"
                 "namespace runtime {\n"
                 "constant uint16_t bloomMasks[2048] = {\n"
                 "   15, 23, 27, 29, 30, 39, 43, 45, 46, 51, 53, 54, 57, 58, 60, 71, 75, 77, 78, 83, 85, 86, 89, 90, 92, 99, 101, 102, 105, 106, 108, 113, 114, 116, 120, 135, 139, 141, 142, 147, 149, 150, 153, 154, 156, 163, 165, 166, 169, 170, 172, 177, 178, 180, 184, 195, 197, 198, 201, 202, 204, 209, 210, 212, 216, 225, 226, 228, 232, 240, 263, 267, 269, 270, 275, 277, 278, 281, 282, 284, 291, 293, 294, 297, 298, 300, 305, 306, 308, 312, 323, 325, 326, 329, 330, 332, 337, 338, 340, 344, 353, 354, 356, 360, 368, 387, 389, 390, 393, 394, 396, 401, 402, 404, 408, 417, 418, 420, 424, 432, 449, 450, 452, 456, 464, 480, 519, 523,\n"
                 "   525, 526, 531, 533, 534, 537, 538, 540, 547, 549, 550, 553, 554, 556, 561, 562, 564, 568, 579, 581, 582, 585, 586, 588, 593, 594, 596, 600, 609, 610, 612, 616, 624, 643, 645, 646, 649, 650, 652, 657, 658, 660, 664, 673, 674, 676, 680, 688, 705, 706, 708, 712, 720, 736, 771, 773, 774, 777, 778, 780, 785, 786, 788, 792, 801, 802, 804, 808, 816, 833, 834, 836, 840, 848, 864, 897, 898, 900, 904, 912, 928, 960, 1031, 1035, 1037, 1038, 1043, 1045, 1046, 1049, 1050, 1052, 1059, 1061, 1062, 1065, 1066, 1068, 1073, 1074, 1076, 1080, 1091, 1093, 1094, 1097, 1098, 1100, 1105, 1106, 1108, 1112, 1121, 1122, 1124, 1128, 1136, 1155, 1157, 1158, 1161, 1162, 1164, 1169, 1170, 1172, 1176, 1185,\n"
                 "   1186, 1188, 1192, 1200, 1217, 1218, 1220, 1224, 1232, 1248, 1283, 1285, 1286, 1289, 1290, 1292, 1297, 1298, 1300, 1304, 1313, 1314, 1316, 1320, 1328, 1345, 1346, 1348, 1352, 1360, 1376, 1409, 1410, 1412, 1416, 1424, 1440, 1472, 1539, 1541, 1542, 1545, 1546, 1548, 1553, 1554, 1556, 1560, 1569, 1570, 1572, 1576, 1584, 1601, 1602, 1604, 1608, 1616, 1632, 1665, 1666, 1668, 1672, 1680, 1696, 1728, 1793, 1794, 1796, 1800, 1808, 1824, 1856, 1920, 2055, 2059, 2061, 2062, 2067, 2069, 2070, 2073, 2074, 2076, 2083, 2085, 2086, 2089, 2090, 2092, 2097, 2098, 2100, 2104, 2115, 2117, 2118, 2121, 2122, 2124, 2129, 2130, 2132, 2136, 2145, 2146, 2148, 2152, 2160, 2179, 2181, 2182, 2185, 2186, 2188, 2193, 2194, 2196, 2200, 2209, 2210, 2212, 2216, 2224, 2241, 2242, 2244, 2248,\n"
                 "   2256, 2272, 2307, 2309, 2310, 2313, 2314, 2316, 2321, 2322, 2324, 2328, 2337, 2338, 2340, 2344, 2352, 2369, 2370, 2372, 2376, 2384, 2400, 2433, 2434, 2436, 2440, 2448, 2464, 2496, 2563, 2565, 2566, 2569, 2570, 2572, 2577, 2578, 2580, 2584, 2593, 2594, 2596, 2600, 2608, 2625, 2626, 2628, 2632, 2640, 2656, 2689, 2690, 2692, 2696, 2704, 2720, 2752, 2817, 2818, 2820, 2824, 2832, 2848, 2880, 2944, 3075, 3077, 3078, 3081, 3082, 3084, 3089, 3090, 3092, 3096, 3105, 3106, 3108, 3112, 3120, 3137, 3138, 3140, 3144, 3152, 3168, 3201, 3202, 3204, 3208, 3216, 3232, 3264, 3329, 3330, 3332, 3336, 3344, 3360, 3392, 3456, 3585, 3586, 3588, 3592, 3600, 3616, 3648, 3712, 3840, 4103, 4107, 4109, 4110, 4115, 4117, 4118, 4121, 4122, 4124, 4131, 4133, 4134, 4137, 4138, 4140, 4145,\n"
                 "   4146, 4148, 4152, 4163, 4165, 4166, 4169, 4170, 4172, 4177, 4178, 4180, 4184, 4193, 4194, 4196, 4200, 4208, 4227, 4229, 4230, 4233, 4234, 4236, 4241, 4242, 4244, 4248, 4257, 4258, 4260, 4264, 4272, 4289, 4290, 4292, 4296, 4304, 4320, 4355, 4357, 4358, 4361, 4362, 4364, 4369, 4370, 4372, 4376, 4385, 4386, 4388, 4392, 4400, 4417, 4418, 4420, 4424, 4432, 4448, 4481, 4482, 4484, 4488, 4496, 4512, 4544, 4611, 4613, 4614, 4617, 4618, 4620, 4625, 4626, 4628, 4632, 4641, 4642, 4644, 4648, 4656, 4673, 4674, 4676, 4680, 4688, 4704, 4737, 4738, 4740, 4744, 4752, 4768, 4800, 4865, 4866, 4868, 4872, 4880, 4896, 4928, 4992, 5123, 5125, 5126, 5129, 5130, 5132, 5137, 5138, 5140, 5144, 5153, 5154, 5156, 5160, 5168, 5185, 5186, 5188, 5192, 5200, 5216, 5249, 5250, 5252, 5256,\n"
                 "   5264, 5280, 5312, 5377, 5378, 5380, 5384, 5392, 5408, 5440, 5504, 5633, 5634, 5636, 5640, 5648, 5664, 5696, 5760, 5888, 6147, 6149, 6150, 6153, 6154, 6156, 6161, 6162, 6164, 6168, 6177, 6178, 6180, 6184, 6192, 6209, 6210, 6212, 6216, 6224, 6240, 6273, 6274, 6276, 6280, 6288, 6304, 6336, 6401, 6402, 6404, 6408, 6416, 6432, 6464, 6528, 6657, 6658, 6660, 6664, 6672, 6688, 6720, 6784, 6912, 7169, 7170, 7172, 7176, 7184, 7200, 7232, 7296, 7424, 7680, 8199, 8203, 8205, 8206, 8211, 8213, 8214, 8217, 8218, 8220, 8227, 8229, 8230, 8233, 8234, 8236, 8241, 8242, 8244, 8248, 8259, 8261, 8262, 8265, 8266, 8268, 8273, 8274, 8276, 8280, 8289, 8290, 8292, 8296, 8304, 8323, 8325, 8326, 8329, 8330, 8332, 8337, 8338, 8340, 8344, 8353, 8354, 8356, 8360, 8368, 8385, 8386, 8388,\n"
                 "   8392, 8400, 8416, 8451, 8453, 8454, 8457, 8458, 8460, 8465, 8466, 8468, 8472, 8481, 8482, 8484, 8488, 8496, 8513, 8514, 8516, 8520, 8528, 8544, 8577, 8578, 8580, 8584, 8592, 8608, 8640, 8707, 8709, 8710, 8713, 8714, 8716, 8721, 8722, 8724, 8728, 8737, 8738, 8740, 8744, 8752, 8769, 8770, 8772, 8776, 8784, 8800, 8833, 8834, 8836, 8840, 8848, 8864, 8896, 8961, 8962, 8964, 8968, 8976, 8992, 9024, 9088, 9219, 9221, 9222, 9225, 9226, 9228, 9233, 9234, 9236, 9240, 9249, 9250, 9252, 9256, 9264, 9281, 9282, 9284, 9288, 9296, 9312, 9345, 9346, 9348, 9352, 9360, 9376, 9408, 9473, 9474, 9476, 9480, 9488, 9504, 9536, 9600, 9729, 9730, 9732, 9736, 9744, 9760, 9792, 9856, 9984, 10243, 10245, 10246, 10249, 10250, 10252, 10257, 10258, 10260, 10264, 10273, 10274, 10276, 10280, 10288, 10305,\n"
                 "   10306, 10308, 10312, 10320, 10336, 10369, 10370, 10372, 10376, 10384, 10400, 10432, 10497, 10498, 10500, 10504, 10512, 10528, 10560, 10624, 10753, 10754, 10756, 10760, 10768, 10784, 10816, 10880, 11008, 11265, 11266, 11268, 11272, 11280, 11296, 11328, 11392, 11520, 11776, 12291, 12293, 12294, 12297, 12298, 12300, 12305, 12306, 12308, 12312, 12321, 12322, 12324, 12328, 12336, 12353, 12354, 12356, 12360, 12368, 12384, 12417, 12418, 12420, 12424, 12432, 12448, 12480, 12545, 12546, 12548, 12552, 12560, 12576, 12608, 12672, 12801, 12802, 12804, 12808, 12816, 12832, 12864, 12928, 13056, 13313, 13314, 13316, 13320, 13328, 13344, 13376, 13440, 13568, 13824, 14337, 14338, 14340, 14344, 14352, 14368, 14400, 14464, 14592, 14848, 15360, 16391, 16395, 16397, 16398, 16403, 16405, 16406, 16409, 16410, 16412, 16419, 16421, 16422, 16425, 16426, 16428, 16433, 16434, 16436, 16440, 16451, 16453, 16454,\n"
                 "   16457, 16458, 16460, 16465, 16466, 16468, 16472, 16481, 16482, 16484, 16488, 16496, 16515, 16517, 16518, 16521, 16522, 16524, 16529, 16530, 16532, 16536, 16545, 16546, 16548, 16552, 16560, 16577, 16578, 16580, 16584, 16592, 16608, 16643, 16645, 16646, 16649, 16650, 16652, 16657, 16658, 16660, 16664, 16673, 16674, 16676, 16680, 16688, 16705, 16706, 16708, 16712, 16720, 16736, 16769, 16770, 16772, 16776, 16784, 16800, 16832, 16899, 16901, 16902, 16905, 16906, 16908, 16913, 16914, 16916, 16920, 16929, 16930, 16932, 16936, 16944, 16961, 16962, 16964, 16968, 16976, 16992, 17025, 17026, 17028, 17032, 17040, 17056, 17088, 17153, 17154, 17156, 17160, 17168, 17184, 17216, 17280, 17411, 17413, 17414, 17417, 17418, 17420, 17425, 17426, 17428, 17432, 17441, 17442, 17444, 17448, 17456, 17473, 17474, 17476, 17480, 17488, 17504, 17537, 17538, 17540, 17544, 17552, 17568, 17600, 17665, 17666, 17668,\n"
                 "   17672, 17680, 17696, 17728, 17792, 17921, 17922, 17924, 17928, 17936, 17952, 17984, 18048, 18176, 18435, 18437, 18438, 18441, 18442, 18444, 18449, 18450, 18452, 18456, 18465, 18466, 18468, 18472, 18480, 18497, 18498, 18500, 18504, 18512, 18528, 18561, 18562, 18564, 18568, 18576, 18592, 18624, 18689, 18690, 18692, 18696, 18704, 18720, 18752, 18816, 18945, 18946, 18948, 18952, 18960, 18976, 19008, 19072, 19200, 19457, 19458, 19460, 19464, 19472, 19488, 19520, 19584, 19712, 19968, 20483, 20485, 20486, 20489, 20490, 20492, 20497, 20498, 20500, 20504, 20513, 20514, 20516, 20520, 20528, 20545, 20546, 20548, 20552, 20560, 20576, 20609, 20610, 20612, 20616, 20624, 20640, 20672, 20737, 20738, 20740, 20744, 20752, 20768, 20800, 20864, 20993, 20994, 20996, 21000, 21008, 21024, 21056, 21120, 21248, 21505, 21506, 21508, 21512, 21520, 21536, 21568, 21632, 21760, 22016, 22529, 22530, 22532, 22536,\n"
                 "   22544, 22560, 22592, 22656, 22784, 23040, 23552, 24579, 24581, 24582, 24585, 24586, 24588, 24593, 24594, 24596, 24600, 24609, 24610, 24612, 24616, 24624, 24641, 24642, 24644, 24648, 24656, 24672, 24705, 24706, 24708, 24712, 24720, 24736, 24768, 24833, 24834, 24836, 24840, 24848, 24864, 24896, 24960, 25089, 25090, 25092, 25096, 25104, 25120, 25152, 25216, 25344, 25601, 25602, 25604, 25608, 25616, 25632, 25664, 25728, 25856, 26112, 26625, 26626, 26628, 26632, 26640, 26656, 26688, 26752, 26880, 27136, 27648, 28673, 28674, 28676, 28680, 28688, 28704, 28736, 28800, 28928, 29184, 29696, 30720, 32775, 32779, 32781, 32782, 32787, 32789, 32790, 32793, 32794, 32796, 32803, 32805, 32806, 32809, 32810, 32812, 32817, 32818, 32820, 32824, 32835, 32837, 32838, 32841, 32842, 32844, 32849, 32850, 32852, 32856, 32865, 32866, 32868, 32872, 32880, 32899, 32901, 32902, 32905, 32906, 32908, 32913, 32914,\n"
                 "   32916, 32920, 32929, 32930, 32932, 32936, 32944, 32961, 32962, 32964, 32968, 32976, 32992, 33027, 33029, 33030, 33033, 33034, 33036, 33041, 33042, 33044, 33048, 33057, 33058, 33060, 33064, 33072, 33089, 33090, 33092, 33096, 33104, 33120, 33153, 33154, 33156, 33160, 33168, 33184, 33216, 33283, 33285, 33286, 33289, 33290, 33292, 33297, 33298, 33300, 33304, 33313, 33314, 33316, 33320, 33328, 33345, 33346, 33348, 33352, 33360, 33376, 33409, 33410, 33412, 33416, 33424, 33440, 33472, 33537, 33538, 33540, 33544, 33552, 33568, 33600, 33664, 33795, 33797, 33798, 33801, 33802, 33804, 33809, 33810, 33812, 33816, 33825, 33826, 33828, 33832, 33840, 33857, 33858, 33860, 33864, 33872, 33888, 33921, 33922, 33924, 33928, 33936, 33952, 33984, 34049, 34050, 34052, 34056, 34064, 34080, 34112, 34176, 34305, 34306, 34308, 34312, 34320, 34336, 34368, 34432, 34560, 34819, 34821, 34822, 34825, 34826, 34828,\n"
                 "   34833, 34834, 34836, 34840, 34849, 34850, 34852, 34856, 34864, 34881, 34882, 34884, 34888, 34896, 34912, 34945, 34946, 34948, 34952, 34960, 34976, 35008, 35073, 35074, 35076, 35080, 35088, 35104, 35136, 35200, 35329, 35330, 35332, 35336, 35344, 35360, 35392, 35456, 35584, 35841, 35842, 35844, 35848, 35856, 35872, 35904, 35968, 36096, 36352, 36867, 36869, 36870, 36873, 36874, 36876, 36881, 36882, 36884, 36888, 36897, 36898, 36900, 36904, 36912, 36929, 36930, 36932, 36936, 36944, 36960, 36993, 36994, 36996, 37000, 37008, 37024, 37056, 37121, 37122, 37124, 37128, 37136, 37152, 37184, 37248, 37377, 37378, 37380, 37384, 37392, 37408, 37440, 37504, 37632, 37889, 37890, 37892, 37896, 37904, 37920, 37952, 38016, 38144, 38400, 38913, 38914, 38916, 38920, 38928, 38944, 38976, 39040, 39168, 39424, 39936, 40963, 40965, 40966, 40969, 40970, 40972, 40977, 40978, 40980, 40984, 40993, 40994, 40996,\n"
                 "   41000, 41008, 41025, 41026, 41028, 41032, 41040, 41056, 41089, 41090, 41092, 41096, 41104, 41120, 41152, 41217, 41218, 41220, 41224, 41232, 41248, 41280, 41344, 41473, 41474, 41476, 41480, 41488, 41504, 41536, 41600, 41728, 41985, 41986, 41988, 41992, 42000, 42016, 42048, 42112, 42240, 42496, 43009, 43010, 43012, 43016, 43024, 43040, 43072, 43136, 43264, 43520, 44032, 45057, 45058, 45060, 45064, 45072, 45088, 45120, 45184, 45312, 45568, 46080, 47104, 49155, 49157, 49158, 49161, 49162, 49164, 49169, 49170, 49172, 49176, 49185, 49186, 49188, 49192, 49200, 49217, 49218, 49220, 49224, 49232, 49248, 49281, 49282, 49284, 49288, 49296, 49312, 49344, 49409, 49410, 49412, 49416, 49424, 49440, 49472, 49536, 49665, 49666, 49668, 49672, 49680, 49696, 49728, 49792, 49920, 50177, 50178, 50180, 50184, 50192, 50208, 50240, 50304, 50432, 50688, 51201, 51202, 51204, 51208, 51216, 51232, 51264, 51328,\n"
                 "   51456, 51712, 52224, 53249, 53250, 53252, 53256, 53264, 53280, 53312, 53376, 53504, 53760, 54272, 55296, 57345, 57346, 57348, 57352, 57360, 57376, 57408, 57472, 57600, 57856, 58368, 59392, 61440,\n"
                 "   75, 83, 90, 99, 116, 135, 139, 172, 284, 298, 464, 547, 556, 564, 582, 594, 657, 658, 705, 771, 780, 928, 960, 1045, 1098, 1158, 1176, 1185, 1186, 1283, 1346, 1424, 1576, 2059, 2067, 2083, 2085, 2089, 2115, 2181, 2186, 2188, 2194, 2310, 2369, 2372, 2632, 3105, 3106, 3152, 3392, 3840, 4121, 4138, 4140, 4152, 4208, 4234, 4241, 4362, 4364, 4418, 4488, 4613, 4617, 4674, 4744, 4752, 4992, 5123, 5126, 5132, 5138, 5140, 5256, 6210, 6276, 7176, 8214, 8218, 8233, 8248, 8329, 8337, 8340, 8344, 8360, 8386, 8392, 8416, 8457, 8472, 8488, 8592, 9352, 9476, 9600, 9736, 9744, 9792, 10336, 10376, 10500, 10512, 10754, 11266, 12291, 12300, 12306, 12308, 12322, 12324, 12420, 12432, 12560, 13314, 13316, 13440, 13824, 16397, 16453, 16529, 16580, 16688, 16906, 16929, 16962, 16968,\n"
                 "   17040, 17160, 17411, 17414, 17428, 17448, 17473, 17480, 17504, 17538, 17544, 17665, 17680, 17928, 17984, 18512, 18696, 18945, 19008, 19464, 19488, 20497, 20500, 20513, 20546, 20548, 20612, 20624, 22530, 24593, 24612, 24644, 24706, 25089, 25092, 25096, 25104, 32779, 32789, 32794, 32824, 32850, 32905, 32914, 32929, 32962, 32976, 33060, 33410, 33424, 33664, 33825, 33921, 33922, 33936, 34052, 34080, 34308, 34822, 34828, 34856, 34881, 34884, 34945, 36096, 36884, 36898, 36932, 37056, 37184, 37377, 38016, 38914, 38928, 41120, 41152, 41600, 42240, 43520, 45312, 49155, 49157, 49169, 49172, 49186, 49296, 49410, 49536, 50178, 50184, 50192, 52224, 53280, 54272, 55296, 57352, 57360, 57600, 57856, 59392\n"
                 "};\n"
                 "template<typename T>\n"
                 "bool matchesTag(device T *ptr, size_t hash) {\n"
                 "    uint16_t entry = reinterpret_cast<uintptr_t>(ptr);\n"
                 "    uint16_t tag = bloomMasks[hash >> (64 - 11)];\n"
                 "    return !(tag & ~entry);\n"
                 "}\n"
                 "template<typename T>\n"
                 "device T *untag(device T *ptr) {\n"
                 "    return reinterpret_cast<device T *>(reinterpret_cast<uintptr_t>(ptr) >> 16);\n"
                 "}\n"
                 "} // namespace runtime\n"
                 "inline uint64_t bswap64(uint64_t x) {\n"
                 "    return ((x & 0x00000000000000FFULL) << 56) | ((x & 0x000000000000FF00ULL) << 40) |\n"
                 "           ((x & 0x0000000000FF0000ULL) << 24) | ((x & 0x00000000FF000000ULL) << 8) |\n"
                 "           ((x & 0x000000FF00000000ULL) >> 8)  | ((x & 0x0000FF0000000000ULL) >> 24) |\n"
                 "           ((x & 0x00FF000000000000ULL) >> 40) | ((x & 0xFF00000000000000ULL) >> 56);\n"
                 "}\n"
                 // NOTE: must stay identical to writeMetalHostPreamble's copy below.
                 // The old m1^bswap64(m1) form is bswap-invariant (a byte palindrome), which
                 // made hash_combine (h2^bswap(h1)) degenerate to plain XOR: commutative
                 // (hash(a,b)==hash(b,a)) and self-cancelling (hash(a,a,c)==hash_64(c) for
                 // ALL a) -- q3.1's 150 group keys produced only 66 distinct hashes, so every
                 // key ping-ponged its dedup-cache slot and the fragment merge had to fold
                 // ~1.08M duplicate entries down to 150 groups. The xorshift-multiply
                 // finalizer breaks the palindrome (full 64-bit entropy) and the salt keeps
                 // hash_64(0) != 0 (0 is a cache-empty sentinel). The rotate+multiply combine
                 // is neither commutative nor self-cancelling.
                 // Caveat: intentionally diverges from runtime/Hash.cpp (dbHash64), which
                 // persisted .hashidx files depend on -- fine as long as Metal-JIT'd code
                 // never probes a persisted hash index with a preamble-computed hash (no
                 // current lowering does).
                 "size_t hash_64(size_t val) {\n"
                 "    size_t p1 = 11400714819323198549ull;\n"
                 "    size_t h = (val ^ p1) * p1;\n"
                 "    h ^= h >> 32;\n"
                 "    h *= 0xd6e8feb86659fd93ull;\n"
                 "    h ^= h >> 32;\n"
                 "    return h;\n"
                 "}\n"
                 "size_t hash_combine(size_t h1, size_t h2) {\n"
                 "    return (((h1 << 27) | (h1 >> 37)) ^ h2) * 11400714819323198549ull;\n"
                 "}\n"
              << std::endl;
}
// The Metal GPU backend (LINGODB_GPU_TARGET=METAL): MSL device code and C++ host code, compiled
// with the Apple toolchain at query time.
std::unique_ptr<lingodb::execution::ExecutionBackend> lingodb::execution::createGPUBackend() {
   return std::make_unique<MetalCBackend>();
}

// Metal host-code preamble (includes + hash helpers) prepended to the emitted host C++.
void lingodb::execution::writeMetalHostPreamble(std::ostream& outputFile) {
   outputFile << "#include<cstdint>\n"
                 "#include<tuple>\n"
                 "#include<bit>\n"
                 "#include<math.h>\n"
                 "#include \"lingodb/runtime/helpers.h\"\n"
                 "#include \"lingodb/runtime/Buffer.h\"\n"
                 "#include \"lingodb/runtime/GPU/DeviceRTWrapper.h\"\n"
                 "namespace runtime=lingodb::runtime;\n"
                 //"namespace std {\n"
                 //"template <>\n"
                 //"struct make_unsigned<__int128> {\n"
                 //"   typedef __uint128_t type;\n"
                 //"};\n"
                 //"}\n"
                 // Must stay identical to writeMetalDevicePreamble's hash pair above (see
                 // the degeneracy note there): all Metal-JIT'd code (host + device) hashes
                 // with this one scheme.
                 "size_t hash_64(size_t val){\n"
                 "\tsize_t p1=11400714819323198549ull;\n"
                 "\tsize_t h=(val^p1)*p1;\n"
                 "\th ^= h >> 32;\n"
                 "\th *= 0xd6e8feb86659fd93ull;\n"
                 "\th ^= h >> 32;\n"
                 "\treturn h;\n"
                 "}"
                 "size_t hash_combine(size_t h1, size_t h2){\n"
                 "\treturn (((h1 << 27) | (h1 >> 37)) ^ h2) * 11400714819323198549ull;\n"
                 "}\n"
                 "extern \"C\" size_t hashVarLenData(runtime::VarLen32);\n"
                 ""
              << std::endl;
}
