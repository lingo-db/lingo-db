#ifndef LINGODB_RUNTIME_GPU_METAL_SOFTF64_H
#define LINGODB_RUNTIME_GPU_METAL_SOFTF64_H

// IEEE-754 binary64 in software for Metal, which has no `double`. The JIT device preamble
// (MetalCBackend.cpp) includes this right after Int128Metal, and the MetalCEmitter maps f64 to
// SoftF64 in device code, so f64 SSA values, arithmetic, comparisons and casts in the emitted
// MSL compile unchanged. SoftF64 holds the raw bits (8 bytes, 8-aligned -- the same layout as a
// host `double`, so tuples shared with the host match).
//
// add/sub/mul/div/sqrt are exact with round-to-nearest-even (ports of the Berkeley SoftFloat 3
// algorithms; div and sqrt use bit-serial long division / square root instead of SoftFloat's
// reciprocal approximations). NaN results are the default quiet NaN; exception flags are not
// tracked. Comparisons follow IEEE (unordered compares are false, except !=).
//
// Requires Int128Metal (lo/hi longs) to be defined before inclusion. Also compiles as host C++
// (only to test it against native double), so MSL-only constructs sit behind the shims below.

#ifdef __METAL_VERSION__
#define SOFTF64_CLZ64(x) static_cast<int>(clz(static_cast<ulong>(x)))
#define SOFTF64_FLOAT_BITS(f) as_type<uint>(f)
#define SOFTF64_BITS_FLOAT(u) as_type<float>(u)
#define SOFTF64_CONSTANT constant
#else
#include <cstring>
typedef unsigned long ulong;
typedef unsigned int uint;
#define SOFTF64_CLZ64(x) ((x) ? __builtin_clzl(x) : 64)
inline uint softf64FloatBits(float f) {
   uint u;
   std::memcpy(&u, &f, 4);
   return u;
}
inline float softf64BitsFloat(uint u) {
   float f;
   std::memcpy(&f, &u, 4);
   return f;
}
#define SOFTF64_FLOAT_BITS(f) softf64FloatBits(f)
#define SOFTF64_BITS_FLOAT(u) softf64BitsFloat(u)
#define SOFTF64_CONSTANT
#endif

namespace softf64 {
struct U128 {
   ulong hi;
   ulong lo;
};
struct ExpSig {
   long exp;
   ulong sig;
};

inline ulong pack(bool sign, long exp, ulong sig) { return (static_cast<ulong>(sign) << 63) + (static_cast<ulong>(exp) << 52) + sig; }
inline bool signOf(ulong a) { return (a >> 63) != 0; }
inline long expOf(ulong a) { return static_cast<long>((a >> 52) & 0x7FF); }
inline ulong fracOf(ulong a) { return a & 0x000FFFFFFFFFFFFFul; }
inline bool isNaN(ulong a) { return ((~a & 0x7FF0000000000000ul) == 0) && fracOf(a) != 0; }
SOFTF64_CONSTANT constexpr ulong kDefaultNaN = 0x7FF8000000000000ul;

inline U128 mul64To128(ulong a, ulong b) {
   const ulong a0 = a & 0xFFFFFFFFul, a1 = a >> 32, b0 = b & 0xFFFFFFFFul, b1 = b >> 32;
   const ulong p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
   const ulong mid = (p00 >> 32) + (p01 & 0xFFFFFFFFul) + (p10 & 0xFFFFFFFFul);
   U128 r;
   r.hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
   r.lo = a * b;
   return r;
}
inline bool le128(U128 a, U128 b) { return a.hi < b.hi || (a.hi == b.hi && a.lo <= b.lo); }

inline ulong shiftRightJam(ulong a, long dist) {
   return dist < 63 ? (a >> dist) | static_cast<ulong>((a << (-dist & 63)) != 0) : static_cast<ulong>(a != 0);
}
// sig has its leading bit at bit 62 and 10 rounding bits below the 53 kept;
// the packed value is sig * 2^(exp - 0x3FF - 61) (SoftFloat's softfloat_roundPackToF64).
inline ulong roundPack(bool sign, long exp, ulong sig) {
   uint roundBits = static_cast<uint>(sig & 0x3FF);
   if (static_cast<ulong>(exp) >= 0x7FD) {
      if (exp < 0) {
         sig = shiftRightJam(sig, -exp);
         exp = 0;
         roundBits = static_cast<uint>(sig & 0x3FF);
      } else if (exp > 0x7FD || sig + 0x200 >= 0x8000000000000000ul) {
         return pack(sign, 0x7FF, 0); // overflow -> infinity
      }
   }
   sig = (sig + 0x200) >> 10;
   sig &= ~static_cast<ulong>(roundBits == 0x200); // ties to even
   if (!sig) exp = 0;
   return pack(sign, exp, sig);
}
inline ulong normRoundPack(bool sign, long exp, ulong sig) {
   const int shift = SOFTF64_CLZ64(sig) - 1;
   exp -= shift;
   if (shift >= 10 && static_cast<ulong>(exp) < 0x7FD) return pack(sign, sig ? exp : 0, sig << (shift - 10));
   return roundPack(sign, exp, sig << shift);
}
// subnormal fraction -> exponent + significand normalized to an implicit bit at 52
inline ExpSig normSubnormal(ulong sig) {
   const int shift = SOFTF64_CLZ64(sig) - 11;
   ExpSig r;
   r.exp = 1 - shift;
   r.sig = sig << shift;
   return r;
}

inline ulong addMags(ulong a, ulong b, bool signZ) {
   long expA = expOf(a), expB = expOf(b);
   ulong sigA = fracOf(a), sigB = fracOf(b);
   const long expDiff = expA - expB;
   long expZ;
   ulong sigZ;
   if (!expDiff) {
      if (!expA) return a + sigB;
      if (expA == 0x7FF) return (sigA | sigB) ? kDefaultNaN : a;
      expZ = expA;
      sigZ = (0x0020000000000000ul + sigA + sigB) << 9;
   } else {
      sigA <<= 9;
      sigB <<= 9;
      if (expDiff < 0) {
         if (expB == 0x7FF) return sigB ? kDefaultNaN : pack(signZ, 0x7FF, 0);
         expZ = expB;
         sigA = expA ? sigA + 0x2000000000000000ul : sigA << 1;
         sigA = shiftRightJam(sigA, -expDiff);
      } else {
         if (expA == 0x7FF) return sigA ? kDefaultNaN : a;
         expZ = expA;
         sigB = expB ? sigB + 0x2000000000000000ul : sigB << 1;
         sigB = shiftRightJam(sigB, expDiff);
      }
      sigZ = 0x2000000000000000ul + sigA + sigB;
      if (sigZ < 0x4000000000000000ul) {
         --expZ;
         sigZ <<= 1;
      }
   }
   return roundPack(signZ, expZ, sigZ);
}

inline ulong subMags(ulong a, ulong b, bool signZ) {
   long expA = expOf(a), expB = expOf(b);
   ulong sigA = fracOf(a), sigB = fracOf(b);
   const long expDiff = expA - expB;
   if (!expDiff) {
      if (expA == 0x7FF) return kDefaultNaN;
      long sigDiff = static_cast<long>(sigA) - static_cast<long>(sigB);
      if (!sigDiff) return pack(false, 0, 0); // x - x = +0 under round-to-nearest
      if (expA) --expA;
      if (sigDiff < 0) {
         signZ = !signZ;
         sigDiff = -sigDiff;
      }
      long shift = SOFTF64_CLZ64(static_cast<ulong>(sigDiff)) - 11;
      long expZ = expA - shift;
      if (expZ < 0) {
         shift = expA;
         expZ = 0;
      }
      return pack(signZ, expZ, static_cast<ulong>(sigDiff) << shift);
   }
   sigA <<= 10;
   sigB <<= 10;
   long expZ;
   ulong sigZ;
   if (expDiff < 0) {
      signZ = !signZ;
      if (expB == 0x7FF) return sigB ? kDefaultNaN : pack(signZ, 0x7FF, 0);
      sigA += expA ? 0x4000000000000000ul : sigA;
      sigA = shiftRightJam(sigA, -expDiff);
      sigB |= 0x4000000000000000ul;
      expZ = expB;
      sigZ = sigB - sigA;
   } else {
      if (expA == 0x7FF) return sigA ? kDefaultNaN : a;
      sigB += expB ? 0x4000000000000000ul : sigB;
      sigB = shiftRightJam(sigB, expDiff);
      sigA |= 0x4000000000000000ul;
      expZ = expA;
      sigZ = sigA - sigB;
   }
   return normRoundPack(signZ, expZ - 1, sigZ);
}

inline ulong add(ulong a, ulong b) { return signOf(a) == signOf(b) ? addMags(a, b, signOf(a)) : subMags(a, b, signOf(a)); }
inline ulong sub(ulong a, ulong b) { return signOf(a) == signOf(b) ? subMags(a, b, signOf(a)) : addMags(a, b, signOf(a)); }

inline ulong mul(ulong a, ulong b) {
   const bool signZ = signOf(a) != signOf(b);
   long expA = expOf(a), expB = expOf(b);
   ulong sigA = fracOf(a), sigB = fracOf(b);
   if (expA == 0x7FF || expB == 0x7FF) {
      if (isNaN(a) || isNaN(b)) return kDefaultNaN;
      const bool otherZero = expA == 0x7FF ? !(expB | sigB) : !(expA | sigA);
      return otherZero ? kDefaultNaN : pack(signZ, 0x7FF, 0); // inf * 0 = NaN
   }
   if (!expA) {
      if (!sigA) return pack(signZ, 0, 0);
      ExpSig n = normSubnormal(sigA);
      expA = n.exp;
      sigA = n.sig;
   }
   if (!expB) {
      if (!sigB) return pack(signZ, 0, 0);
      ExpSig n = normSubnormal(sigB);
      expB = n.exp;
      sigB = n.sig;
   }
   long expZ = expA + expB - 0x3FF;
   sigA = (sigA | 0x0010000000000000ul) << 10;
   sigB = (sigB | 0x0010000000000000ul) << 11;
   const U128 p = mul64To128(sigA, sigB);
   ulong sigZ = p.hi | static_cast<ulong>(p.lo != 0);
   if (sigZ < 0x4000000000000000ul) {
      --expZ;
      sigZ <<= 1;
   }
   return roundPack(signZ, expZ, sigZ);
}

inline ulong div(ulong a, ulong b) {
   const bool signZ = signOf(a) != signOf(b);
   long expA = expOf(a), expB = expOf(b);
   ulong sigA = fracOf(a), sigB = fracOf(b);
   if (expA == 0x7FF) {
      if (sigA || isNaN(b) || expB == 0x7FF) return kDefaultNaN; // NaN or inf/inf
      return pack(signZ, 0x7FF, 0);
   }
   if (expB == 0x7FF) return sigB ? kDefaultNaN : pack(signZ, 0, 0);
   if (!expB) {
      if (!sigB) return (expA | sigA) ? pack(signZ, 0x7FF, 0) : kDefaultNaN; // x/0 = inf, 0/0 = NaN
      ExpSig n = normSubnormal(sigB);
      expB = n.exp;
      sigB = n.sig;
   }
   if (!expA) {
      if (!sigA) return pack(signZ, 0, 0);
      ExpSig n = normSubnormal(sigA);
      expA = n.exp;
      sigA = n.sig;
   }
   long expZ = expA - expB + 0x3FE;
   sigA |= 0x0010000000000000ul;
   sigB |= 0x0010000000000000ul;
   if (sigA < sigB) { // quotient in [0.5, 1): pre-scale so it lands in [1, 2)
      --expZ;
      sigA <<= 1;
   }
   // restoring division: q = floor(sigA * 2^62 / sigB) in [2^62, 2^63), remainder -> sticky
   ulong rem = sigA, q = 0;
   for (int i = 0; i < 63; i++) {
      q <<= 1;
      if (rem >= sigB) {
         rem -= sigB;
         q |= 1;
      }
      rem <<= 1;
   }
   return roundPack(signZ, expZ, q | static_cast<ulong>(rem != 0));
}

inline ulong sqrt(ulong a) {
   const bool signA = signOf(a);
   long expA = expOf(a);
   ulong sigA = fracOf(a);
   if (expA == 0x7FF) return (sigA || signA) ? kDefaultNaN : a; // NaN, sqrt(-inf), sqrt(+inf)
   if (!(expA | sigA)) return a; // +-0
   if (signA) return kDefaultNaN;
   if (!expA) {
      ExpSig n = normSubnormal(sigA);
      expA = n.exp;
      sigA = n.sig;
   }
   const long e = expA - 0x3FF;
   const long expZ = (e >> 1) + 0x3FE; // arithmetic shift: floor(e / 2)
   ulong m = sigA | 0x0010000000000000ul;
   if (e & 1) m <<= 1;
   // q = floor(sqrt(m * 2^72)) in [2^62, 2^63), bit by bit; remainder -> sticky
   U128 radicand;
   radicand.hi = m << 8; // m * 2^72 = (m << 8) * 2^64
   radicand.lo = 0;
   ulong q = 0;
   for (int bit = 62; bit >= 0; bit--) {
      const ulong t = q | (1ul << bit);
      if (le128(mul64To128(t, t), radicand)) q = t;
   }
   const U128 sq = mul64To128(q, q);
   return roundPack(false, expZ, q | static_cast<ulong>(sq.hi != radicand.hi || sq.lo != radicand.lo));
}

inline bool eq(ulong a, ulong b) { return !isNaN(a) && !isNaN(b) && (a == b || ((a | b) << 1) == 0); }
inline bool lt(ulong a, ulong b) {
   if (isNaN(a) || isNaN(b)) return false;
   const bool sA = signOf(a), sB = signOf(b);
   if (sA != sB) return sA && ((a | b) << 1) != 0;
   return a != b && (sA != (a < b));
}
inline bool le(ulong a, ulong b) {
   if (isNaN(a) || isNaN(b)) return false;
   const bool sA = signOf(a), sB = signOf(b);
   if (sA != sB) return sA || ((a | b) << 1) == 0;
   return a == b || (sA != (a < b));
}

inline ulong fromI64(long v) {
   const bool sign = v < 0;
   if (!(static_cast<ulong>(v) & 0x7FFFFFFFFFFFFFFFul)) return sign ? pack(true, 0x43E, 0) : 0;
   const ulong absV = sign ? 0ul - static_cast<ulong>(v) : static_cast<ulong>(v);
   return normRoundPack(sign, 0x43C, absV);
}
inline ulong fromU64(ulong v) {
   if (!v) return 0;
   if (v & 0x8000000000000000ul) return roundPack(false, 0x43D, shiftRightJam(v, 1));
   return normRoundPack(false, 0x43C, v);
}
// signed 128-bit (two's complement hi:lo) -> double, round to nearest even
inline ulong fromI128(long lo, long hi) {
   const bool sign = hi < 0;
   ulong l = static_cast<ulong>(lo), h = static_cast<ulong>(hi);
   if (sign) { // negate
      l = ~l + 1;
      h = ~h + (l == 0 ? 1 : 0);
   }
   if (!h) {
      if (!(l & 0x8000000000000000ul)) return l ? normRoundPack(sign, 0x43C, l) : 0;
      return roundPack(sign, 0x43D, shiftRightJam(l, 1));
   }
   // n significant bits (65..128); keep the top 63 with a sticky bit
   const long shift = 64 - SOFTF64_CLZ64(h) + 1; // n - 63, in [2, 65]
   ulong sig;
   if (shift < 64) {
      sig = (h << (64 - shift)) | (l >> shift) | static_cast<ulong>((l << (64 - shift)) != 0);
   } else { // only -2^127 reaches 128 significant bits
      const long hs = shift - 64;
      sig = (h >> hs) | static_cast<ulong>((h & ((1ul << hs) - 1)) != 0 || l != 0);
   }
   return roundPack(sign, 0x43C + shift, sig);
}
// truncation toward zero (fptosi); out-of-range values wrap like the hardware conversion
inline long toI64(ulong a) {
   const long exp = expOf(a);
   if (exp < 0x3FF) return 0;
   const ulong sig = fracOf(a) | 0x0010000000000000ul;
   const long shift = exp - 0x433;
   const ulong mag = shift >= 0 ? (shift < 64 ? sig << shift : 0) : sig >> -shift;
   return signOf(a) ? -static_cast<long>(mag) : static_cast<long>(mag);
}
// truncation toward zero into a 128-bit (lo, hi) pair
inline U128 toI128(ulong a) {
   U128 r;
   r.hi = 0;
   r.lo = 0;
   const long exp = expOf(a);
   if (exp < 0x3FF) return r;
   const ulong sig = fracOf(a) | 0x0010000000000000ul;
   const long shift = exp - 0x433;
   if (shift < 0) {
      r.lo = sig >> -shift;
   } else if (shift < 64) {
      r.lo = sig << shift;
      r.hi = shift ? sig >> (64 - shift) : 0;
   } else if (shift < 128) {
      r.hi = sig << (shift - 64);
   }
   if (signOf(a)) {
      r.lo = ~r.lo + 1;
      r.hi = ~r.hi + (r.lo == 0 ? 1 : 0);
   }
   return r;
}
inline ulong fromF32(float f) {
   const uint u = SOFTF64_FLOAT_BITS(f);
   const bool sign = (u >> 31) != 0;
   long exp = (u >> 23) & 0xFF;
   ulong frac = u & 0x7FFFFF;
   if (exp == 0xFF) return frac ? kDefaultNaN : pack(sign, 0x7FF, 0);
   if (!exp) {
      if (!frac) return pack(sign, 0, 0);
      const int shift = SOFTF64_CLZ64(frac) - 40; // normalize to the f32 implicit bit (23)
      frac = (frac << shift) & 0x7FFFFF;
      exp = 1 - shift;
   }
   return pack(sign, exp + 0x380, frac << 29);
}
inline float toF32(ulong a) {
   const bool sign = signOf(a);
   const long exp = expOf(a);
   const ulong frac = fracOf(a);
   if (exp == 0x7FF) return SOFTF64_BITS_FLOAT(frac ? 0x7FC00000u : ((static_cast<uint>(sign) << 31) | 0x7F800000u));
   // 30-bit significand (leading bit at 29 for normals) with sticky, SoftFloat's f64_to_f32
   ulong sig = (frac >> 22) | static_cast<ulong>((frac & 0x3FFFFF) != 0);
   if (!(exp | static_cast<long>(sig))) return SOFTF64_BITS_FLOAT(static_cast<uint>(sign) << 31);
   sig |= 0x40000000;
   long e = exp - 0x381;
   uint roundBits = static_cast<uint>(sig & 0x7F);
   if (static_cast<ulong>(e) >= 0xFD) {
      if (e < 0) {
         sig = shiftRightJam(sig, -e);
         e = 0;
         roundBits = static_cast<uint>(sig & 0x7F);
      } else if (e > 0xFD || sig + 0x40 >= 0x80000000ul) {
         return SOFTF64_BITS_FLOAT((static_cast<uint>(sign) << 31) | 0x7F800000u);
      }
   }
   sig = (sig + 0x40) >> 7;
   sig &= ~static_cast<ulong>(roundBits == 0x40);
   if (!sig) e = 0;
   return SOFTF64_BITS_FLOAT((static_cast<uint>(sign) << 31) + (static_cast<uint>(e) << 23) + static_cast<uint>(sig));
}
} // namespace softf64

struct SoftF64 {
   ulong bits;
   SoftF64() : bits(0) {}
   static SoftF64 fromBits(ulong b) {
      SoftF64 r;
      r.bits = b;
      return r;
   }
   explicit SoftF64(long v) : bits(softf64::fromI64(v)) {}
   explicit SoftF64(int v) : bits(softf64::fromI64(v)) {}
   explicit SoftF64(ulong v) : bits(softf64::fromU64(v)) {}
   explicit SoftF64(uint v) : bits(softf64::fromU64(v)) {}
   explicit SoftF64(float f) : bits(softf64::fromF32(f)) {}
   explicit SoftF64(Int128Metal v) : bits(softf64::fromI128(v.lo, v.hi)) {}
   explicit operator long() const { return softf64::toI64(bits); }
   explicit operator int() const { return static_cast<int>(softf64::toI64(bits)); }
   explicit operator float() const { return softf64::toF32(bits); }
   explicit operator Int128Metal() const {
      const softf64::U128 r = softf64::toI128(bits);
      return Int128Metal(static_cast<long>(r.lo), static_cast<long>(r.hi));
   }
};
inline SoftF64 operator+(SoftF64 a, SoftF64 b) { return SoftF64::fromBits(softf64::add(a.bits, b.bits)); }
inline SoftF64 operator-(SoftF64 a, SoftF64 b) { return SoftF64::fromBits(softf64::sub(a.bits, b.bits)); }
inline SoftF64 operator*(SoftF64 a, SoftF64 b) { return SoftF64::fromBits(softf64::mul(a.bits, b.bits)); }
inline SoftF64 operator/(SoftF64 a, SoftF64 b) { return SoftF64::fromBits(softf64::div(a.bits, b.bits)); }
inline SoftF64 operator-(SoftF64 a) { return SoftF64::fromBits(a.bits ^ 0x8000000000000000ul); }
inline bool operator==(SoftF64 a, SoftF64 b) { return softf64::eq(a.bits, b.bits); }
inline bool operator!=(SoftF64 a, SoftF64 b) { return !softf64::eq(a.bits, b.bits); }
inline bool operator<(SoftF64 a, SoftF64 b) { return softf64::lt(a.bits, b.bits); }
inline bool operator<=(SoftF64 a, SoftF64 b) { return softf64::le(a.bits, b.bits); }
inline bool operator>(SoftF64 a, SoftF64 b) { return softf64::lt(b.bits, a.bits); }
inline bool operator>=(SoftF64 a, SoftF64 b) { return softf64::le(b.bits, a.bits); }
inline SoftF64 softSqrt(SoftF64 a) { return SoftF64::fromBits(softf64::sqrt(a.bits)); }

#endif // LINGODB_RUNTIME_GPU_METAL_SOFTF64_H
