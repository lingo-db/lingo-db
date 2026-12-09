#include <metal_stdlib>

using namespace metal;

// Metal port of the CUDA device date runtime (DateFuncs.cu). Dates are
// nanoseconds since the Unix epoch; civil conversion uses Howard Hinnant's
// pure-integer civil-from-days algorithm
// (http://howardhinnant.github.io/date_algorithms.html), same as CUDA, so no
// calendar library is needed on the device. Plain C++ linkage: the generated
// kernels declare these as int64_t(int64_t) and the C++-mangled AIR symbols
// must match (MSL has no extern "C" — see StringFuncs.metal).

namespace {
constant constexpr int64_t kNanosPerDay = 86400000000000LL;
constant constexpr int64_t kNanosPerHour = 3600000000000LL;
constant constexpr int64_t kNanosPerMinute = 60000000000LL;
constant constexpr int64_t kNanosPerSecond = 1000000000LL;

inline int64_t floorDiv(int64_t a, int64_t b) {
   int64_t q = a / b;
   if ((a % b != 0) && ((a < 0) != (b < 0))) q--;
   return q;
}

// days since 1970-01-01 -> civil (year, month[1-12], day[1-31])
inline void civilFromDays(int64_t z, thread int64_t& y, thread int64_t& m, thread int64_t& d) {
   z += 719468;
   int64_t era = (z >= 0 ? z : z - 146096) / 146097;
   int64_t doe = z - era * 146097; // [0, 146096]
   int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365; // [0, 399]
   int64_t yr = yoe + era * 400;
   int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
   int64_t mp = (5 * doy + 2) / 153; // [0, 11]
   d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
   m = mp < 10 ? mp + 3 : mp - 9; // [1, 12]
   y = yr + (m <= 2 ? 1 : 0);
}
inline int64_t nanosInDay(int64_t date) {
   return date - floorDiv(date, kNanosPerDay) * kNanosPerDay;
}
} // namespace

int64_t _mlir_ciface_dateRuntime_extractYear(int64_t date) {
   int64_t y, m, d;
   civilFromDays(floorDiv(date, kNanosPerDay), y, m, d);
   return y;
}
int64_t _mlir_ciface_dateRuntime_extractMonth(int64_t date) {
   int64_t y, m, d;
   civilFromDays(floorDiv(date, kNanosPerDay), y, m, d);
   return m;
}
int64_t _mlir_ciface_dateRuntime_extractDay(int64_t date) {
   int64_t y, m, d;
   civilFromDays(floorDiv(date, kNanosPerDay), y, m, d);
   return d;
}
int64_t _mlir_ciface_dateRuntime_extractHour(int64_t date) {
   return nanosInDay(date) / kNanosPerHour;
}
int64_t _mlir_ciface_dateRuntime_extractMinute(int64_t date) {
   return (nanosInDay(date) / kNanosPerMinute) % 60;
}
int64_t _mlir_ciface_dateRuntime_extractSecond(int64_t date) {
   return (nanosInDay(date) / kNanosPerSecond) % 60;
}
