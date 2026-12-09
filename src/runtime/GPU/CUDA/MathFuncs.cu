#include <stdint.h>

// Device implementations of FloatRuntime (alternative_prefix::cuda("floatRuntime")),
// DecimalRuntime ("decimalRuntime") and IntegerRuntime ("intRuntime"). The double
// functions map directly onto CUDA's libdevice math intrinsics, which clang inlines
// into the bitcode. Decimal round mirrors src/runtime/DecimalRuntime.cpp on the scaled integer
// representation: more than half a unit rounds away from zero, exactly half rounds toward zero.
// IntegerRuntime::randomInRange is intentionally not implemented: it is stateful
// host-side RNG and never appears in analytical queries.

extern "C" __device__ double _mlir_ciface_floatRuntime_sqrt(double x) {
   return sqrt(x);
}
extern "C" __device__ double _mlir_ciface_floatRuntime_sin(double x) {
   return sin(x);
}
extern "C" __device__ double _mlir_ciface_floatRuntime_cos(double x) {
   return cos(x);
}
extern "C" __device__ double _mlir_ciface_floatRuntime_arcsin(double x) {
   return asin(x);
}
extern "C" __device__ double _mlir_ciface_floatRuntime_exp(double x) {
   return exp(x);
}
extern "C" __device__ double _mlir_ciface_floatRuntime_log(double x) {
   return log(x);
}
extern "C" __device__ double _mlir_ciface_floatRuntime_erf(double x) {
   return erf(x);
}
extern "C" __device__ double _mlir_ciface_floatRuntime_pow(double x, double y) {
   return pow(x, y);
}

namespace {
__device__ constexpr int64_t powersOfTen[19] = {
   1ll, 10ll, 100ll, 1000ll, 10000ll, 100000ll, 1000000ll, 10000000ll, 100000000ll,
   1000000000ll, 10000000000ll, 100000000000ll, 1000000000000ll, 10000000000000ll,
   100000000000000ll, 1000000000000000ll, 10000000000000000ll,
   100000000000000000ll, 1000000000000000000ll};
} // namespace

extern "C" __device__ __int128 _mlir_ciface_decimalRuntime_round(__int128 value, int64_t digits, int64_t scale) {
   auto roundBy = scale - digits;
   if (digits >= scale) {
      return value; // no rounding necessary
   }
   // Decimals have up to 38 digits, the table ends at 10^18.
   __int128 shift = 1;
   for (int64_t left = roundBy; left > 0;) {
      const int64_t step = left > 18 ? 18 : left;
      shift *= powersOfTen[step];
      left -= step;
   }
   auto divided = value / shift;
   auto remainder = value % shift;
   auto res = divided;
   if (value > 0) {
      res += (remainder > (shift / 2)) ? 1 : 0;
   } else {
      res -= (-remainder > (shift / 2)) ? 1 : 0;
   }
   return res * shift;
}

extern "C" __device__ int64_t _mlir_ciface_intRuntime_round64(int64_t value, int64_t roundByScale) {
   return value;
}
extern "C" __device__ int32_t _mlir_ciface_intRuntime_round32(int32_t value, int64_t roundByScale) {
   return value;
}
extern "C" __device__ int16_t _mlir_ciface_intRuntime_round16(int16_t value, int64_t roundByScale) {
   return value;
}
extern "C" __device__ int8_t _mlir_ciface_intRuntime_round8(int8_t value, int64_t roundByScale) {
   return value;
}
extern "C" __device__ int64_t _mlir_ciface_intRuntime_sqrt(int64_t value) {
   return static_cast<int64_t>(sqrt(static_cast<double>(value)));
}
