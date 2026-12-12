// s390x VXE tiles for the indexed decode GEMMs in decode.cpp (bf16 KV cache).
//
//   qk_tile: C[m, n]  = scale * sum_k A[m, k] * B[idx[n], k]            (query @ key)
//   pv_tile: C[m, n]  = C[m, n] * scale[m] + sum_k A[m, k] * B[idx[k], n] (attn @ value)
//
// Accumulation is fp32; bf16 is widened by placing each halfword in the high half of an fp32 lane.
#pragma once

#include <ATen/ATen.h>
#include <vecintrin.h>

#include <cstdint>
#include <cstring>

namespace s390x {
namespace decode_vxe {

using vfloat = __vector float;
using vushort = __vector unsigned short;

inline float bf16_to_float(const at::BFloat16* p) {
  uint32_t u = static_cast<uint32_t>(p->x) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// Big-endian: merging a bf16 halfword with a zero halfword yields its fp32 bit pattern.
inline void widen8(const at::BFloat16* p, vfloat& lo, vfloat& hi) {
  const vushort zero = vec_splats((unsigned short)0);
  vushort v = vec_xl(0, reinterpret_cast<const unsigned short*>(p));
  lo = (vfloat)vec_mergeh(v, zero);
  hi = (vfloat)vec_mergel(v, zero);
}

inline float hsum(vfloat v) {
  return v[0] + v[1] + v[2] + v[3];
}

template <int ROWS, int COLS, typename index_t>
inline void qk_tile(
    const at::BFloat16* __restrict__ A,
    const at::BFloat16* __restrict__ B,
    float* __restrict__ C,
    const index_t* __restrict__ indices,
    float scale,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    int64_t K) {
  const at::BFloat16* b_row[COLS];
  for (int n = 0; n < COLS; ++n) {
    b_row[n] = B + static_cast<int64_t>(indices[n]) * ldb;
  }

  vfloat acc[ROWS][COLS];
  for (int m = 0; m < ROWS; ++m) {
    for (int n = 0; n < COLS; ++n) {
      acc[m][n] = vec_splats(0.0f);
    }
  }

  int64_t k = 0;
  for (; k + 8 <= K; k += 8) {
    vfloat a_lo[ROWS], a_hi[ROWS];
    for (int m = 0; m < ROWS; ++m) {
      widen8(A + m * lda + k, a_lo[m], a_hi[m]);
    }
    for (int n = 0; n < COLS; ++n) {
      vfloat b_lo, b_hi;
      widen8(b_row[n] + k, b_lo, b_hi);
      for (int m = 0; m < ROWS; ++m) {
        acc[m][n] = vec_madd(a_lo[m], b_lo, acc[m][n]);
        acc[m][n] = vec_madd(a_hi[m], b_hi, acc[m][n]);
      }
    }
  }

  for (int m = 0; m < ROWS; ++m) {
    for (int n = 0; n < COLS; ++n) {
      float sum = hsum(acc[m][n]);
      for (int64_t kk = k; kk < K; ++kk) {
        sum += bf16_to_float(A + m * lda + kk) * bf16_to_float(b_row[n] + kk);
      }
      C[m * ldc + n] = sum * scale;
    }
  }
}

// One panel of PANEL columns (a multiple of 8): 2 * PANEL / 8 accumulators per row.
template <int ROWS, int PANEL, typename index_t>
inline void pv_panel(
    const float* __restrict__ A,
    const at::BFloat16* __restrict__ B,
    float* __restrict__ C,
    const index_t* __restrict__ indices,
    const float* __restrict__ scale,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    int64_t K) {
  constexpr int V = PANEL / 4;
  vfloat acc[ROWS][V];
  for (int m = 0; m < ROWS; ++m) {
    const vfloat s = vec_splats(scale[m]);
    for (int v = 0; v < V; ++v) {
      acc[m][v] = vec_xl(v * 16, C + m * ldc) * s;
    }
  }

  for (int64_t k = 0; k < K; ++k) {
    const at::BFloat16* b = B + static_cast<int64_t>(indices[k]) * ldb;
    vfloat bv[V];
    for (int v = 0; v < V; v += 2) {
      widen8(b + v * 4, bv[v], bv[v + 1]);
    }
    for (int m = 0; m < ROWS; ++m) {
      const vfloat a = vec_splats(A[m * lda + k]);
      for (int v = 0; v < V; ++v) {
        acc[m][v] = vec_madd(a, bv[v], acc[m][v]);
      }
    }
  }

  for (int m = 0; m < ROWS; ++m) {
    for (int v = 0; v < V; ++v) {
      vec_xst(acc[m][v], v * 16, C + m * ldc);
    }
  }
}

// N_COLS is a multiple of 16; panels keep ROWS * PANEL / 4 accumulators at 16 or fewer.
template <int ROWS, int N_COLS, typename index_t>
inline void pv_tile(
    const float* __restrict__ A,
    const at::BFloat16* __restrict__ B,
    float* __restrict__ C,
    const index_t* __restrict__ indices,
    const float* __restrict__ scale,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    int64_t K) {
  static_assert(N_COLS % 16 == 0);
  constexpr int PANEL = (ROWS <= 2 && N_COLS % 32 == 0) ? 32 : 16;
  for (int n = 0; n < N_COLS; n += PANEL) {
    pv_panel<ROWS, PANEL>(A, B + n, C + n, indices, scale, lda, ldb, ldc, K);
  }
}

}  // namespace decode_vxe
}  // namespace s390x
