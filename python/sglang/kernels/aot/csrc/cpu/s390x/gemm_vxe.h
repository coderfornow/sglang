// s390x VXE bf16 GEMM for weight_packed_linear.
//
// The packed weight keeps the input's shape, dtype and element count. The
// first N / 8 output rows are stored as [K][8] panels, so one 16-byte load at
// (panel, k) yields the 8 row weights for column k; the last N % 8 rows follow
// row-major.
#pragma once

#include <ATen/ATen.h>

#include <optional>

// Pack a [N, K] (or [E, N, K]) bf16 weight into the s390x panel layout.
at::Tensor convert_weight_packed_vxe(at::Tensor& weight);

// bf16 x bf16 -> bf16 linear with fp32 accumulation and optional fp32 bias.
// mat1: [*, K] (last dim contiguous); mat2: raw [N, K] weight or a tensor
// returned by convert_weight_packed_vxe when is_vnni is true.
at::Tensor
weight_packed_linear_vxe(at::Tensor& mat1, at::Tensor& mat2, const std::optional<at::Tensor>& bias, bool is_vnni);
