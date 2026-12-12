// Ops whose only implementations use x86 (AMX/AVX-512) or Arm (NEON) intrinsics.
// Defined here so the extension loads; calling one raises instead.
#include <ATen/ATen.h>

#include <optional>
#include <string>
#include <tuple>
#include <vector>

#define SGLANG_S390X_UNSUPPORTED(name) TORCH_CHECK(false, name " is not implemented on s390x")

std::tuple<at::Tensor, at::Tensor> per_token_quant_int8_cpu(at::Tensor& /*A*/) {
  SGLANG_S390X_UNSUPPORTED("per_token_quant_int8_cpu");
}

at::Tensor int8_scaled_mm_cpu(
    at::Tensor& /*mat1*/,
    at::Tensor& /*mat2*/,
    at::Tensor& /*scales1*/,
    at::Tensor& /*scales2*/,
    const std::optional<at::Tensor>& /*bias*/,
    at::ScalarType /*out_dtype*/,
    bool /*is_vnni*/) {
  SGLANG_S390X_UNSUPPORTED("int8_scaled_mm_cpu");
}

at::Tensor int8_scaled_mm_with_quant(
    at::Tensor& /*mat1*/,
    at::Tensor& /*mat2*/,
    at::Tensor& /*scales2*/,
    const std::optional<at::Tensor>& /*bias*/,
    at::ScalarType /*out_dtype*/,
    bool /*is_vnni*/) {
  SGLANG_S390X_UNSUPPORTED("int8_scaled_mm_with_quant");
}

at::Tensor fused_experts_cpu(
    at::Tensor& /*hidden_states*/,
    at::Tensor& /*w1*/,
    at::Tensor& /*w2*/,
    at::Tensor& /*topk_weights*/,
    at::Tensor& /*topk_ids*/,
    bool /*inplace*/,
    int64_t /*moe_comp_method*/,
    const std::optional<at::Tensor>& /*w1_scale*/,
    const std::optional<at::Tensor>& /*w2_scale*/,
    const std::optional<at::Tensor>& /*w1_zero*/,
    const std::optional<at::Tensor>& /*w2_zero*/,
    const std::optional<std::vector<int64_t>> /*block_size*/,
    const std::optional<at::Tensor>& /*w1_bias*/,
    const std::optional<at::Tensor>& /*w2_bias*/,
    const std::optional<double>& /*alpha*/,
    const std::optional<double>& /*limit*/,
    bool /*is_vnni*/,
    const std::optional<std::string>& /*activation*/) {
  SGLANG_S390X_UNSUPPORTED("fused_experts_cpu");
}
