// s390x VXE helpers shared by the s390x kernels: bf16 <-> fp32 and exp.
//
// Big-endian: a bf16 halfword placed in the high half of a 32-bit lane is
// exactly the fp32 value, so vec_mergeh/vec_mergel with a zero halfword vector
// widen eight bf16 values into two fp32 vectors.
#pragma once

#include <vecintrin.h>

#include <cstdint>

namespace s390x {

using vfloat = __vector float;
using vshort = __vector signed short;

inline vfloat vxe_widen_h(vshort v) {
  const vshort zero = vec_splats((signed short)0);
  return (vfloat)vec_mergeh(v, zero);
}

inline vfloat vxe_widen_l(vshort v) {
  const vshort zero = vec_splats((signed short)0);
  return (vfloat)vec_mergel(v, zero);
}

// Load eight bf16 values (any alignment) as two fp32 vectors.
inline void vxe_load_bf16x8(const uint16_t* p, vfloat& lo, vfloat& hi) {
  vshort v = (vshort)vec_xl(0, reinterpret_cast<const unsigned short*>(p));
  lo = vxe_widen_h(v);
  hi = vxe_widen_l(v);
}

// Round 8 fp32 lanes to bf16 with round-to-nearest-even; NaN maps to 0x7FC0.
// Same arithmetic as c10::BFloat16::round_to_nearest_even: add
// ((u >> 16) & 1) + 0x7FFF, then take the high halfword.
inline vshort vxe_cvt_rne(vfloat f0, vfloat f1) {
  const __vector unsigned int one = vec_splats((unsigned int)1);
  const __vector unsigned int bias = vec_splats((unsigned int)0x7FFF);
  const __vector unsigned int nan_bits = vec_splats((unsigned int)0x7FC00000);
  const __vector unsigned int inf_bits = vec_splats((unsigned int)0x7F800000);
  const __vector unsigned int sign_mask = vec_splats((unsigned int)0x7FFFFFFF);
  const __vector unsigned int sh16 = vec_splats((unsigned int)16);
  // big-endian: the bf16 result lives in the low halfword of every 32-bit lane
  const __vector unsigned char omask = {2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31};

  __vector unsigned int u0 = (__vector unsigned int)f0;
  __vector unsigned int u1 = (__vector unsigned int)f1;
  // NaN <=> |bits| > +inf bits; must be tested on the ORIGINAL value, before
  // the rounding bias turns +-inf into something that looks like a NaN
  __vector __bool int nan0 = vec_cmpgt(u0 & sign_mask, inf_bits);
  __vector __bool int nan1 = vec_cmpgt(u1 & sign_mask, inf_bits);
  u0 = u0 + ((u0 >> sh16) & one) + bias;
  u1 = u1 + ((u1 >> sh16) & one) + bias;
  u0 = vec_sel(u0, nan_bits, nan0);
  u1 = vec_sel(u1, nan_bits, nan1);
  u0 = u0 >> sh16;
  u1 = u1 >> sh16;
  return (vshort)vec_perm(u0, u1, omask);
}

inline void vxe_store_bf16x8(uint16_t* p, vfloat lo, vfloat hi) {
  vec_xst((__vector unsigned short)vxe_cvt_rne(lo, hi), 0, reinterpret_cast<unsigned short*>(p));
}

inline float vxe_hsum(vfloat v) {
  return (v[0] + v[1]) + (v[2] + v[3]);
}

// exp(x), about 1 ulp in fp32 for normal results (Cephes expf): x = n*ln2 + r
// with |r| <= ln2/2, a degree-6 polynomial for exp(r), then scale by 2^n
// through the exponent bits. Results below FLT_MIN flush to 0, x above
// ln(FLT_MAX) gives +inf, and NaN propagates.
inline vfloat vxe_exp(vfloat x0) {
  const vfloat hi = vec_splats(88.7f);
  const vfloat lo = vec_splats(-87.3f);
  const vfloat overflow = vec_splats(88.72283f);
  const vfloat log2e = vec_splats(1.44269504088896341f);
  const vfloat c1 = vec_splats(0.693359375f);
  const vfloat c2 = vec_splats(-2.12194440e-4f);
  const vfloat half = vec_splats(0.5f);
  const vfloat one = vec_splats(1.0f);

  vfloat x = vec_min(vec_max(x0, lo), hi);
  vfloat n = vec_floor(vec_madd(x, log2e, half));
  vfloat r = vec_nmsub(n, c1, x);  // x - n*c1
  r = vec_nmsub(n, c2, r);         // r - n*c2

  vfloat p = vec_splats(1.9875691500e-4f);
  p = vec_madd(p, r, vec_splats(1.3981999507e-3f));
  p = vec_madd(p, r, vec_splats(8.3334519073e-3f));
  p = vec_madd(p, r, vec_splats(4.1665795894e-2f));
  p = vec_madd(p, r, vec_splats(1.6666665459e-1f));
  p = vec_madd(p, r, half);
  p = vec_madd(p, r * r, r + one);

  // n is in [-126, 128]; 2^n is built in two halves so n = 128 does not overflow
  // the exponent field before the final multiply.
  __vector signed int ni = vec_signed(n);
  __vector signed int n1 = ni >> 1;
  __vector signed int n2 = ni - n1;
  const __vector signed int bias = vec_splats((signed int)127);
  vfloat s1 = (vfloat)((n1 + bias) << 23);
  vfloat s2 = (vfloat)((n2 + bias) << 23);
  vfloat res = p * s1 * s2;
  res = vec_sel(res, vec_splats(__builtin_inff()), vec_cmpgt(x0, overflow));
  res = vec_sel(res, vec_splats(0.0f), vec_cmplt(x0, lo));
  return vec_sel(x0, res, vec_cmpeq(x0, x0));
}

}  // namespace s390x
