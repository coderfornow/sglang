// s390x VXE row kernels for bf16 RMSNorm, fused add + RMSNorm and SiLU-and-mul.
// Coverage: bf16, unit last-dim stride, rows that collapse to one row stride;
// anything else returns false and the caller runs the generic kernel.
#pragma once

#include <ATen/ATen.h>

namespace s390x {

bool rmsnorm_vxe(at::Tensor& out, const at::Tensor& input, const at::Tensor& weight, float eps);

// input <- rmsnorm(input + residual) * weight, residual <- input + residual.
bool fused_add_rmsnorm_vxe(at::Tensor& input, at::Tensor& residual, const at::Tensor& weight, float eps);

// out[t, :] = silu(input[t, :d]) * input[t, d:], with d = input.size(-1) / 2.
bool silu_and_mul_vxe(at::Tensor& out, const at::Tensor& input);

}  // namespace s390x
