#include "brgemm_vxe.h"

#include <vecintrin.h>

#include <algorithm>
#include <cstring>

namespace {

// 8 rows x 8 columns: 16 accumulators + 4 widened B + 2 splatted A vectors fit in the 32 vector registers.
constexpr int64_t kMR = 8;
constexpr int64_t kNR = 8;
// K chunk; the chunk's A rows are widened to fp32 on the stack (kMR * kKC * 4 = 8 KB). Must stay even.
constexpr int64_t kKC = 256;

inline float bf16_bits_to_float(uint16_t h) {
  uint32_t u = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// One 16-byte VNNI load holds 4 columns x 2 k: (n0 k0, n0 k1, n1 k0, ...). Big-endian, so a bf16 halfword
// followed by a zero halfword is its fp32 value; these masks pick the k0 or the k1 halfwords into fp32 lanes.
const __vector unsigned char kEvenK = {0, 1, 16, 16, 4, 5, 16, 16, 8, 9, 16, 16, 12, 13, 16, 16};
const __vector unsigned char kOddK = {2, 3, 16, 16, 6, 7, 16, 16, 10, 11, 16, 16, 14, 15, 16, 16};

// C[MR, 8] (+)= a32[MR, kc] @ B[kc, 8]; B points at (chunk's first k pair, panel's first column).
template <int MR>
inline void micro_kernel(
    const float* __restrict__ a32,
    int64_t kc,
    const uint16_t* __restrict__ B,
    int64_t ldb,
    float* __restrict__ C,
    int64_t ldc,
    bool load_C) {
  const __vector unsigned short zero = vec_splats((unsigned short)0);
  __vector float acc[MR][2];
  for (int m = 0; m < MR; ++m) {
    if (load_C) {
      acc[m][0] = vec_xl(0, C + m * ldc);
      acc[m][1] = vec_xl(16, C + m * ldc);
    } else {
      acc[m][0] = vec_splats(0.0f);
      acc[m][1] = vec_splats(0.0f);
    }
  }

  const int64_t num_pairs = kc / 2;
  for (int64_t p = 0; p < num_pairs; ++p) {
    const uint16_t* bp = B + p * 2 * ldb;
    __vector unsigned short v0 = vec_xl(0, bp);
    __vector unsigned short v1 = vec_xl(16, bp);
    __vector float b0_k0 = (__vector float)vec_perm(v0, zero, kEvenK);
    __vector float b0_k1 = (__vector float)vec_perm(v0, zero, kOddK);
    __vector float b1_k0 = (__vector float)vec_perm(v1, zero, kEvenK);
    __vector float b1_k1 = (__vector float)vec_perm(v1, zero, kOddK);
    for (int m = 0; m < MR; ++m) {
      __vector float a_k0 = vec_splats(a32[m * kc + 2 * p]);
      __vector float a_k1 = vec_splats(a32[m * kc + 2 * p + 1]);
      acc[m][0] = vec_madd(a_k0, b0_k0, acc[m][0]);
      acc[m][1] = vec_madd(a_k0, b1_k0, acc[m][1]);
      acc[m][0] = vec_madd(a_k1, b0_k1, acc[m][0]);
      acc[m][1] = vec_madd(a_k1, b1_k1, acc[m][1]);
    }
  }
  if (kc & 1) {
    // odd K: the last k is the k0 half of one more pair
    const uint16_t* bp = B + num_pairs * 2 * ldb;
    __vector float b0_k0 = (__vector float)vec_perm(vec_xl(0, bp), zero, kEvenK);
    __vector float b1_k0 = (__vector float)vec_perm(vec_xl(16, bp), zero, kEvenK);
    for (int m = 0; m < MR; ++m) {
      __vector float a_k0 = vec_splats(a32[m * kc + kc - 1]);
      acc[m][0] = vec_madd(a_k0, b0_k0, acc[m][0]);
      acc[m][1] = vec_madd(a_k0, b1_k0, acc[m][1]);
    }
  }

  for (int m = 0; m < MR; ++m) {
    vec_xst(acc[m][0], 0, C + m * ldc);
    vec_xst(acc[m][1], 16, C + m * ldc);
  }
}

inline void micro_kernel_dispatch(
    int64_t mr, const float* a32, int64_t kc, const uint16_t* B, int64_t ldb, float* C, int64_t ldc, bool load_C) {
  switch (mr) {
#define SGL_S390X_MR_CASE(R)                          \
  case R:                                             \
    micro_kernel<R>(a32, kc, B, ldb, C, ldc, load_C); \
    break;
    SGL_S390X_MR_CASE(1)
    SGL_S390X_MR_CASE(2)
    SGL_S390X_MR_CASE(3)
    SGL_S390X_MR_CASE(4)
    SGL_S390X_MR_CASE(5)
    SGL_S390X_MR_CASE(6)
    SGL_S390X_MR_CASE(7)
    SGL_S390X_MR_CASE(8)
#undef SGL_S390X_MR_CASE
    default:
      TORCH_CHECK(false, "brgemm_vnni: bad row tile ", mr);
  }
}

}  // namespace

namespace s390x {

void brgemm_vnni(
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    bool add_C,
    const at::BFloat16* A,
    const at::BFloat16* B,
    float* C) {
  const uint16_t* a16 = reinterpret_cast<const uint16_t*>(A);
  const uint16_t* b16 = reinterpret_cast<const uint16_t*>(B);
  const int64_t n_full = N - N % kNR;
  alignas(16) float a32[kMR * kKC];

  for (int64_t k0 = 0; k0 < K; k0 += kKC) {
    const int64_t kc = std::min(kKC, K - k0);
    const bool load_C = add_C || k0 > 0;
    // k0 is even, so the chunk starts on a VNNI pair row
    const uint16_t* b_chunk = b16 + (k0 / 2) * 2 * ldb;

    for (int64_t m0 = 0; m0 < M; m0 += kMR) {
      const int64_t mr = std::min(kMR, M - m0);
      for (int64_t m = 0; m < mr; ++m) {
        const uint16_t* src = a16 + (m0 + m) * lda + k0;
        for (int64_t k = 0; k < kc; ++k) {
          a32[m * kc + k] = bf16_bits_to_float(src[k]);
        }
      }

      for (int64_t n0 = 0; n0 < n_full; n0 += kNR) {
        micro_kernel_dispatch(mr, a32, kc, b_chunk + 2 * n0, ldb, C + m0 * ldc + n0, ldc, load_C);
      }
      // N tail (< 8 columns): scalar dot products
      for (int64_t n = n_full; n < N; ++n) {
        for (int64_t m = 0; m < mr; ++m) {
          float s = load_C ? C[(m0 + m) * ldc + n] : 0.0f;
          for (int64_t k = 0; k < kc; ++k) {
            s += a32[m * kc + k] * bf16_bits_to_float(b_chunk[(k / 2) * 2 * ldb + 2 * n + (k & 1)]);
          }
          C[(m0 + m) * ldc + n] = s;
        }
      }
    }
  }
}

// fp16 is not a serving dtype on s390x; a plain reference keeps the extend kernel callable for it.
void brgemm_vnni(
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    bool add_C,
    const at::Half* A,
    const at::Half* B,
    float* C) {
  for (int64_t m = 0; m < M; ++m) {
    for (int64_t n = 0; n < N; ++n) {
      float s = add_C ? C[m * ldc + n] : 0.0f;
      for (int64_t k = 0; k < K; ++k) {
        s += static_cast<float>(A[m * lda + k]) * static_cast<float>(B[(k / 2) * 2 * ldb + 2 * n + (k & 1)]);
      }
      C[m * ldc + n] = s;
    }
  }
}

}  // namespace s390x
