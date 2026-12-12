#include "gemm_vxe.h"

#include <vecintrin.h>

#include <algorithm>
#include <cstring>

#include "common.h"

namespace {

// ---------------------------------------------------------------------------
// bf16 <-> fp32 helpers (big-endian): a bf16 halfword widened into the high
// half of each 32-bit lane is exactly the fp32 value, so vec_mergeh/vec_mergel
// with a zero halfword vector perform the conversion.
// ---------------------------------------------------------------------------

inline __vector float vxe_widen_h(__vector signed short v) {
  const __vector signed short zero = vec_splats((signed short)0);
  return (__vector float)vec_mergeh(v, zero);
}

inline __vector float vxe_widen_l(__vector signed short v) {
  const __vector signed short zero = vec_splats((signed short)0);
  return (__vector float)vec_mergel(v, zero);
}

// Round 8 fp32 lanes to bf16 with round-to-nearest-even; NaN maps to 0x7FC0.
// Same arithmetic as c10::BFloat16::round_to_nearest_even: add
// ((u >> 16) & 1) + 0x7FFF, then take the high halfword.
inline __vector signed short vxe_cvt_rne(__vector float f0, __vector float f1) {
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
  return (__vector signed short)vec_perm(u0, u1, omask);
}

// ---------------------------------------------------------------------------
// Micro-kernel: MR x 8 register tile, C[m][n] += A[m][k] * B[panel][k][j].
// Lanes hold n (4 per accumulator vector, 2 vectors cover the 8 panel rows);
// NR is fixed at 8 because one 16-byte load is exactly 8 bf16 weights.
// A is splatted per (m, k) and widened in registers, B is widened per k; all
// accumulators are fp32 across the whole of K.
//
// Each row pair accumulates into group temporaries that are folded into the
// accumulators every VXE_FOLD_K k's; this two-level sum keeps fp32 rounding
// error at the level of native F.linear on Granite shapes. 64 was measured faster
// and more accurate than 8 and 32 on z17.
// ---------------------------------------------------------------------------

#ifndef VXE_FOLD_K
#define VXE_FOLD_K 64
#endif
// One k-step of one row pair: fma both rows' splatted A values against the
// panel weights at k = kk + J into the pair's group temporaries.
template <bool SINGLE>
struct VxePairStepF {
  template <typename JIC>
  ALWAYS_INLINE void operator()(
      JIC /*jic*/, const signed short* bp, int64_t kk, const __vector signed short* arow, __vector float* t) const {
    constexpr int j = JIC::value;
    __vector signed short wb = vec_xl((kk + j) * 16, bp);
    __vector float wf0 = vxe_widen_h(wb);
    __vector float wf1 = vxe_widen_l(wb);
    __vector float av0 = vxe_widen_h(vec_splat(arow[0], j));
    t[0] = vec_madd(av0, wf0, t[0]);
    t[1] = vec_madd(av0, wf1, t[1]);
    if constexpr (!SINGLE) {
      __vector float av1 = vxe_widen_h(vec_splat(arow[1], j));
      t[2] = vec_madd(av1, wf0, t[2]);
      t[3] = vec_madd(av1, wf1, t[3]);
    }
  }
};

// Full 8-k group for one row pair (or a single row when SINGLE).
template <bool SINGLE>
ALWAYS_INLINE void
vxe_pair_group(const signed short* bp, const signed short* ap, int64_t kk, int64_t lda, __vector float* t) {
  __vector signed short arow[2] = {vec_xl(kk * 2, ap), SINGLE ? vec_splats((signed short)0) : vec_xl(kk * 2, ap + lda)};
  Unroll<8>{}(VxePairStepF<SINGLE>{}, bp, kk, arow, t);
}

template <int MR, bool HAS_BIAS>
inline void vxe_micro_kernel(
    const at::BFloat16* __restrict__ A,
    int64_t lda,
    const at::BFloat16* __restrict__ Bpanel,  // [K][8]
    at::BFloat16* __restrict__ C,
    int64_t ldc,
    const float* __restrict__ bias,  // + panel's first n
    int64_t K) {
  static_assert(MR <= 8, "MR x 2 accumulator vectors must fit in the 32 vector registers");
  static_assert(MR >= 1, "MR must be positive");

  __vector float acc[MR][2];
  if (HAS_BIAS) {
    for (int m = 0; m < MR; ++m) {
      acc[m][0] = vec_xl(0, bias);
      acc[m][1] = vec_xl(16, bias);
    }
  } else {
    const __vector float z = vec_splats(0.0f);
    for (int m = 0; m < MR; ++m) {
      acc[m][0] = z;
      acc[m][1] = z;
    }
  }

  const signed short* __restrict__ bp = reinterpret_cast<const signed short*>(Bpanel);
  const signed short* __restrict__ ap = reinterpret_cast<const signed short*>(A);

  const int64_t k_full = K & ~(int64_t)7;
  // the row-pair loop is outer so only one pair's group temporaries are live
  // at a time; the B line is reloaded per pair (L1-hot, off the fma pipe)
  for (int m = 0; m + 1 < MR; m += 2) {
    __vector float t[4] = {vec_splats(0.0f), vec_splats(0.0f), vec_splats(0.0f), vec_splats(0.0f)};
    // prefetch the B panel stream ahead; a prefetch past the end of the panel
    // is a no-op, no bound check needed
    constexpr int64_t PF_BYTES = 2048;
    for (int64_t kk = 0; kk < k_full; kk += 8) {
      __builtin_prefetch(reinterpret_cast<const char*>(bp) + kk * 16 + PF_BYTES, 0, 3);
      vxe_pair_group<false>(bp, ap + m * lda, kk, lda, t);
      if ((kk + 8) % VXE_FOLD_K == 0) {
        acc[m][0] = acc[m][0] + t[0];
        acc[m][1] = acc[m][1] + t[1];
        acc[m + 1][0] = acc[m + 1][0] + t[2];
        acc[m + 1][1] = acc[m + 1][1] + t[3];
        t[0] = vec_splats(0.0f);
        t[1] = vec_splats(0.0f);
        t[2] = vec_splats(0.0f);
        t[3] = vec_splats(0.0f);
      }
    }
    // fold the in-flight group (a no-op if the last group just folded)
    acc[m][0] = acc[m][0] + t[0];
    acc[m][1] = acc[m][1] + t[1];
    acc[m + 1][0] = acc[m + 1][0] + t[2];
    acc[m + 1][1] = acc[m + 1][1] + t[3];
  }
  if constexpr (MR & 1) {
    constexpr int m = MR - 1;
    __vector float t[4] = {vec_splats(0.0f), vec_splats(0.0f), vec_splats(0.0f), vec_splats(0.0f)};
    for (int64_t kk = 0; kk < k_full; kk += 8) {
      vxe_pair_group<true>(bp, ap + m * lda, kk, lda, t);
      if ((kk + 8) % VXE_FOLD_K == 0) {
        acc[m][0] = acc[m][0] + t[0];
        acc[m][1] = acc[m][1] + t[1];
        t[0] = vec_splats(0.0f);
        t[1] = vec_splats(0.0f);
      }
    }
    acc[m][0] = acc[m][0] + t[0];
    acc[m][1] = acc[m][1] + t[1];
  }
  // scalar K tail: avoids reading past the last A row (which could fault or
  // pull in non-finite garbage that 0*Inf would turn into NaN)
  for (int64_t k = k_full; k < K; ++k) {
    __vector signed short wb = vec_xl(k * 16, bp);
    __vector float wf0 = vxe_widen_h(wb);
    __vector float wf1 = vxe_widen_l(wb);
    for (int m = 0; m < MR; ++m) {
      __vector float av = vec_splats(static_cast<float>(A[m * lda + k]));
      acc[m][0] = vec_madd(av, wf0, acc[m][0]);
      acc[m][1] = vec_madd(av, wf1, acc[m][1]);
    }
  }

  for (int m = 0; m < MR; ++m) {
    __vector signed short ob = vxe_cvt_rne(acc[m][0], acc[m][1]);
    vec_xst(ob, 0, reinterpret_cast<signed short*>(C + m * ldc));
  }
}

// Row-major tail rows (N % 8): plain dot products, lanes over k. At most 7
// rows, so this path is sized for correctness, not speed.
template <int MR, bool HAS_BIAS>
inline void vxe_tail_rows(
    const at::BFloat16* __restrict__ A,
    int64_t lda,
    const at::BFloat16* __restrict__ Wrows,  // [rem][K] row-major
    at::BFloat16* __restrict__ C,            // + first tail output column
    int64_t ldc,
    const float* __restrict__ bias,  // + first tail output column
    int64_t K,
    int rem) {
  const signed short* __restrict__ ap = reinterpret_cast<const signed short*>(A);
  const int64_t k_full = K & ~(int64_t)7;
  for (int m = 0; m < MR; ++m) {
    const signed short* arow = ap + m * lda;
    for (int r = 0; r < rem; ++r) {
      const signed short* wp = reinterpret_cast<const signed short*>(Wrows + r * K);
      float acc = HAS_BIAS ? bias[r] : 0.0f;
      __vector float acc0 = vec_splats(0.0f);
      __vector float acc1 = vec_splats(0.0f);
      for (int64_t kk = 0; kk < k_full; kk += 8) {
        __vector signed short wv = vec_xl(kk * 2, wp);
        __vector signed short av = vec_xl(kk * 2, arow);
        acc0 = vec_madd(vxe_widen_h(av), vxe_widen_h(wv), acc0);
        acc1 = vec_madd(vxe_widen_l(av), vxe_widen_l(wv), acc1);
      }
      float s = ((acc0[0] + acc0[1]) + (acc0[2] + acc0[3])) + ((acc1[0] + acc1[1]) + (acc1[2] + acc1[3]));
      for (int64_t k = k_full; k < K; ++k) {
        s += static_cast<float>(A[m * lda + k]) * static_cast<float>(Wrows[r * K + k]);
      }
      // c10::BFloat16(float) is round-to-nearest-even with NaN -> 0x7FC0
      C[m * ldc + r] = at::BFloat16(acc + s);
    }
  }
}

// ---------------------------------------------------------------------------
// Driver. One code path for decode and prefill: parallel_2d over
// (M blocks of 8) x (N panels of 8 plus an optional tail block). For M <= 8
// the M dimension collapses and every thread streams a contiguous slab of
// weight panels exactly once (bandwidth-bound decode); for larger M each
// thread's panel slab stays L2-resident across its M blocks (compute-bound
// prefill).
// ---------------------------------------------------------------------------

template <bool HAS_BIAS>
void vxe_gemm_driver(
    const at::BFloat16* __restrict__ A,
    int64_t lda,
    const at::BFloat16* __restrict__ B,  // packed panels + tail rows
    at::BFloat16* __restrict__ C,
    int64_t ldc,
    const float* __restrict__ bias,
    int64_t M,
    int64_t N,
    int64_t K) {
  constexpr int64_t MR = 8;
  const int64_t MB = div_up<int64_t>(M, MR);
  const int64_t NP = N / 8;   // full [K][8] panels
  const int64_t rem = N % 8;  // trailing rows stored row-major
  const int64_t NB = NP + (rem ? 1 : 0);
  const at::BFloat16* Btail = B + NP * K * 8;

  parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    for (int64_t mb = mb0; mb < mb1; ++mb) {
      const int64_t m0 = mb * MR;
      const int64_t m_size = std::min(MR, M - m0);
      const at::BFloat16* Am = A + m0 * lda;

#define VXE_MICRO_LOOP(MR_V)                                                                            \
  for (int64_t np = nb0; np < nb1; ++np) {                                                              \
    if (np < NP) {                                                                                      \
      vxe_micro_kernel<MR_V, HAS_BIAS>(                                                                 \
          Am, lda, B + np * K * 8, C + m0 * ldc + np * 8, ldc, HAS_BIAS ? bias + np * 8 : nullptr, K);  \
    } else {                                                                                            \
      vxe_tail_rows<MR_V, HAS_BIAS>(                                                                    \
          Am, lda, Btail, C + m0 * ldc + NP * 8, ldc, HAS_BIAS ? bias + NP * 8 : nullptr, K, (int)rem); \
    }                                                                                                   \
  }

      switch (m_size) {
        case 1:
          VXE_MICRO_LOOP(1)
          break;
        case 2:
          VXE_MICRO_LOOP(2)
          break;
        case 3:
          VXE_MICRO_LOOP(3)
          break;
        case 4:
          VXE_MICRO_LOOP(4)
          break;
        case 5:
          VXE_MICRO_LOOP(5)
          break;
        case 6:
          VXE_MICRO_LOOP(6)
          break;
        case 7:
          VXE_MICRO_LOOP(7)
          break;
        case 8:
          VXE_MICRO_LOOP(8)
          break;
        default:
          TORCH_CHECK(false, "unexpected M block size ", m_size);
      }
#undef VXE_MICRO_LOOP
    }
  });
}

}  // anonymous namespace

at::Tensor convert_weight_packed_vxe(at::Tensor& weight) {
  CHECK_INPUT(weight);
  TORCH_CHECK(
      weight.scalar_type() == at::kBFloat16, "s390x weight packing supports bfloat16 only, got ", weight.scalar_type());

  const int64_t ndim = weight.ndimension();
  TORCH_CHECK(ndim == 2 || ndim == 3, "expect weight to be 2d or 3d, got ", ndim, "d tensor.");

  const int64_t E = ndim == 3 ? weight.size(0) : 1;
  const int64_t N = ndim == 3 ? weight.size(1) : weight.size(0);
  const int64_t K = ndim == 3 ? weight.size(2) : weight.size(1);
  TORCH_CHECK(N >= 0 && K >= 1, "invalid weight shape N=", N, " K=", K);

  const int64_t NP = N / 8;
  const int64_t rem = N % 8;
  const int64_t panel_elems = K * 8;
  const int64_t w_stride = N * K;

  // same shape, dtype and element count as the input: the first NP panels are
  // stored [K][8] (one 16-byte load = 8 output rows at one k), the remaining
  // N % 8 rows are appended row-major
  auto packed = at::empty_like(weight);

  const at::BFloat16* w = weight.data_ptr<at::BFloat16>();
  at::BFloat16* pk = packed.data_ptr<at::BFloat16>();

  if (N > 0 && K > 0) {
    at::parallel_for(0, E * N, 0, [&](int64_t begin, int64_t end) {
      int64_t e{0}, n{0};
      data_index_init(begin, e, E, n, N);
      for (int64_t i = begin; i < end; ++i) {
        const at::BFloat16* src = w + e * w_stride + n * K;
        if (n < NP * 8) {
          at::BFloat16* dst = pk + e * w_stride + (n / 8) * panel_elems + (n % 8);
          for (int64_t k = 0; k < K; ++k) {
            dst[k * 8] = src[k];
          }
        } else {
          // trailing rows: contiguous copy
          at::BFloat16* dst = pk + e * w_stride + NP * panel_elems + (n - NP * 8) * K;
          std::memcpy(dst, src, sizeof(at::BFloat16) * K);
        }
        data_index_step(e, E, n, N);
      }
    });
  }
  return packed;
}

at::Tensor
weight_packed_linear_vxe(at::Tensor& mat1, at::Tensor& mat2, const std::optional<at::Tensor>& bias, bool is_vnni) {
  TORCH_CHECK(
      mat1.scalar_type() == at::kBFloat16 && mat2.scalar_type() == at::kBFloat16,
      "weight_packed_linear on s390x supports bfloat16, got ",
      mat1.scalar_type(),
      " x ",
      mat2.scalar_type());
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(mat1);
  CHECK_CPU(mat2);

  const int64_t ndim = mat1.ndimension();
  TORCH_CHECK(ndim >= 2, "expect mat1 to be at least 2d, got ", ndim, "d tensor.");
  auto input_sizes = mat1.sizes().vec();

  at::Tensor packed;
  int64_t N = 0;
  int64_t K = 0;
  if (is_vnni) {
    // packed weights keep the input's [N, K] shape on s390x
    CHECK_INPUT(mat2);
    CHECK_DIM(2, mat2);
    N = mat2.size(0);
    K = mat2.size(1);
    packed = mat2;
  } else {
    CHECK_INPUT(mat2);
    CHECK_DIM(2, mat2);
    N = mat2.size(0);
    K = mat1.size(ndim - 1);
    CHECK_EQ(mat2.size(1), K);
    packed = convert_weight_packed_vxe(mat2);
  }
  CHECK_EQ(mat1.size(ndim - 1), K);

  const int64_t M = mat1.numel() / K;
  // Leading dims may not collapse (transposed or expanded views); reshape copies only then.
  const at::Tensor a2d = mat1.reshape({M, K});

  const float* bias_data = nullptr;
  if (bias.has_value()) {
    CHECK_INPUT(bias.value());
    TORCH_CHECK(bias.value().scalar_type() == at::kFloat, "bias must be float32");
    CHECK_EQ(bias.value().size(0), N);
    bias_data = bias.value().data_ptr<float>();
  }

  auto out = at::empty({M, N}, mat1.options());
  if (M > 0 && N > 0) {
    const int64_t lda = a2d.stride(0);
    AT_DISPATCH_BOOL(bias_data != nullptr, has_bias, [&] {
      vxe_gemm_driver<has_bias>(
          a2d.data_ptr<at::BFloat16>(),
          lda,
          packed.data_ptr<at::BFloat16>(),
          out.data_ptr<at::BFloat16>(),
          N,
          bias_data,
          M,
          N,
          K);
    });
  }

  input_sizes[ndim - 1] = N;
  return out.view(input_sizes);
}
