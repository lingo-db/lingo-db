#include <stdint.h>

// Device implementations of DateRuntime extract* (annotated alternative_prefix::cuda("dateRuntime")).
// Dates are nanoseconds since the Unix epoch. The host uses the arrow vendored date library; on the
// device we use Howard Hinnant's pure-integer civil-from-days algorithm
// (http://howardhinnant.github.io/date_algorithms.html) so no host calendar lib is needed.
namespace {
constexpr int64_t kNanosPerDay = 86400000000000LL;
constexpr int64_t kNanosPerHour = 3600000000000LL;
constexpr int64_t kNanosPerMinute = 60000000000LL;
constexpr int64_t kNanosPerSecond = 1000000000LL;

__device__ inline int64_t floorDiv(int64_t a, int64_t b) {
   int64_t q = a / b;
   if ((a % b != 0) && ((a < 0) != (b < 0))) q--;
   return q;
}

// days since 1970-01-01 -> civil (year, month[1-12], day[1-31])
__device__ inline void civilFromDays(int64_t z, int64_t& y, int64_t& m, int64_t& d) {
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
__device__ inline int64_t nanosInDay(int64_t date) {
   return date - floorDiv(date, kNanosPerDay) * kNanosPerDay;
}
} // namespace

extern "C" __device__ int64_t _mlir_ciface_dateRuntime_extractYear(int64_t date) {
   int64_t y, m, d;
   civilFromDays(floorDiv(date, kNanosPerDay), y, m, d);
   return y;
}
extern "C" __device__ int64_t _mlir_ciface_dateRuntime_extractMonth(int64_t date) {
   int64_t y, m, d;
   civilFromDays(floorDiv(date, kNanosPerDay), y, m, d);
   return m;
}
extern "C" __device__ int64_t _mlir_ciface_dateRuntime_extractDay(int64_t date) {
   int64_t y, m, d;
   civilFromDays(floorDiv(date, kNanosPerDay), y, m, d);
   return d;
}
extern "C" __device__ int64_t _mlir_ciface_dateRuntime_extractHour(int64_t date) {
   return nanosInDay(date) / kNanosPerHour;
}
extern "C" __device__ int64_t _mlir_ciface_dateRuntime_extractMinute(int64_t date) {
   return (nanosInDay(date) / kNanosPerMinute) % 60;
}
extern "C" __device__ int64_t _mlir_ciface_dateRuntime_extractSecond(int64_t date) {
   return (nanosInDay(date) / kNanosPerSecond) % 60;
}
