// s390x replacement for at::native::cpublas::brgemm in the attention kernels.
//
// oneDNN has no ukernel on s390x, so cpublas::brgemm only raises there. This
// keeps the same contract the attention kernels rely on:
//   C[M, N] (fp32, ldc) (+)= A[M, K] (lda) @ B[K, N]
// with B in VNNI layout: element (k, n) sits at B[(k / 2) * 2 * ldb + 2 * n + k % 2].
#pragma once

#include <ATen/ATen.h>

#include <cstdint>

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
    float* C);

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
    float* C);

}  // namespace s390x
