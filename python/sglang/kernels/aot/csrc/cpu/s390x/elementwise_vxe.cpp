#include "elementwise_vxe.h"

#include <ATen/Parallel.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "vec_vxe.h"

namespace s390x {
namespace {

// A tensor read as [rows, cols] with unit column stride and one row stride.
struct Rows {
  int64_t rows{0};
  int64_t cols{0};
  int64_t stride{0};
};

bool as_rows(const at::Tensor& t, Rows& r) {
  if (t.scalar_type() != at::kBFloat16 || t.dim() < 1 || t.stride(-1) != 1) {
    return false;
  }
  r.cols = t.size(-1);
  r.rows = r.cols == 0 ? 0 : t.numel() / r.cols;
  // Leading dims must collapse into one uniformly strided row index; size-1 dims
  // carry no stride information and are skipped.
  r.stride = r.cols;
  int64_t expected = -1;
  for (int64_t d = t.dim() - 2; d >= 0; --d) {
    if (t.size(d) == 1) {
      continue;
    }
    if (expected < 0) {
      r.stride = t.stride(d);
    } else if (t.stride(d) != expected) {
      return false;
    }
    expected = t.stride(d) * t.size(d);
  }
  // Overlapping rows would race between threads on writes.
  return r.rows <= 1 || r.stride >= r.cols;
}

inline const uint16_t* bits(const at::Tensor& t) {
  return reinterpret_cast<const uint16_t*>(t.data_ptr<at::BFloat16>());
}

inline uint16_t* bits(at::Tensor& t) {
  return reinterpret_cast<uint16_t*>(t.data_ptr<at::BFloat16>());
}

inline float to_f(uint16_t b) {
  return static_cast<float>(c10::BFloat16(b, c10::BFloat16::from_bits()));
}

inline uint16_t to_bf(float f) {
  return c10::BFloat16(f).x;
}

// out = (x + residual) * rsqrt(mean((x + residual)^2) + eps) * w, in fp32.
// With HAS_RES the fp32 sum is also rounded back into residual. out may alias x.
template <bool HAS_RES>
void rmsnorm_row(uint16_t* out, const uint16_t* x, uint16_t* res, const uint16_t* w, int64_t D, float eps) {
  vfloat acc0 = vec_splats(0.0f), acc1 = acc0, acc2 = acc0, acc3 = acc0;
  int64_t d = 0;
  for (; d + 16 <= D; d += 16) {
    vfloat a0, a1, a2, a3;
    vxe_load_bf16x8(x + d, a0, a1);
    vxe_load_bf16x8(x + d + 8, a2, a3);
    if constexpr (HAS_RES) {
      vfloat r0, r1, r2, r3;
      vxe_load_bf16x8(res + d, r0, r1);
      vxe_load_bf16x8(res + d + 8, r2, r3);
      a0 += r0;
      a1 += r1;
      a2 += r2;
      a3 += r3;
    }
    acc0 = vec_madd(a0, a0, acc0);
    acc1 = vec_madd(a1, a1, acc1);
    acc2 = vec_madd(a2, a2, acc2);
    acc3 = vec_madd(a3, a3, acc3);
  }
  float sum = vxe_hsum((acc0 + acc1) + (acc2 + acc3));
  for (; d < D; ++d) {
    float v = to_f(x[d]);
    if constexpr (HAS_RES) {
      v += to_f(res[d]);
    }
    sum += v * v;
  }

  const float scale = 1.0f / std::sqrt(sum / static_cast<float>(D) + eps);
  const vfloat vscale = vec_splats(scale);
  for (d = 0; d + 8 <= D; d += 8) {
    vfloat a0, a1, w0, w1;
    vxe_load_bf16x8(x + d, a0, a1);
    if constexpr (HAS_RES) {
      vfloat r0, r1;
      vxe_load_bf16x8(res + d, r0, r1);
      a0 += r0;
      a1 += r1;
      vxe_store_bf16x8(res + d, a0, a1);
    }
    vxe_load_bf16x8(w + d, w0, w1);
    vxe_store_bf16x8(out + d, (a0 * vscale) * w0, (a1 * vscale) * w1);
  }
  for (; d < D; ++d) {
    float v = to_f(x[d]);
    if constexpr (HAS_RES) {
      v += to_f(res[d]);
      res[d] = to_bf(v);
    }
    out[d] = to_bf((v * scale) * to_f(w[d]));
  }
}

template <bool HAS_RES>
void rmsnorm_rows(
    uint16_t* out,
    int64_t out_stride,
    const uint16_t* x,
    int64_t x_stride,
    uint16_t* res,
    int64_t res_stride,
    const uint16_t* w,
    int64_t M,
    int64_t D,
    float eps) {
  // Arbitrary; about 16K elements per task keeps the OpenMP fork cost small.
  const int64_t grain = std::max<int64_t>(1, 16384 / std::max<int64_t>(D, 1));
  at::parallel_for(0, M, grain, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      rmsnorm_row<HAS_RES>(out + i * out_stride, x + i * x_stride, HAS_RES ? res + i * res_stride : nullptr, w, D, eps);
    }
  });
}

inline vfloat silu(vfloat x) {
  const vfloat one = vec_splats(1.0f);
  return x / (one + vxe_exp(-x));
}

}  // namespace

bool rmsnorm_vxe(at::Tensor& out, const at::Tensor& input, const at::Tensor& weight, float eps) {
  Rows in, o;
  if (!as_rows(input, in) || !as_rows(out, o) || !weight.is_contiguous() || weight.scalar_type() != at::kBFloat16) {
    return false;
  }
  rmsnorm_rows<false>(bits(out), o.stride, bits(input), in.stride, nullptr, 0, bits(weight), in.rows, in.cols, eps);
  return true;
}

bool fused_add_rmsnorm_vxe(at::Tensor& input, at::Tensor& residual, const at::Tensor& weight, float eps) {
  Rows in, r;
  if (!as_rows(input, in) || !as_rows(residual, r) || !weight.is_contiguous() ||
      weight.scalar_type() != at::kBFloat16) {
    return false;
  }
  rmsnorm_rows<true>(
      bits(input), in.stride, bits(input), in.stride, bits(residual), r.stride, bits(weight), in.rows, in.cols, eps);
  return true;
}

bool silu_and_mul_vxe(at::Tensor& out, const at::Tensor& input) {
  Rows in, o;
  if (!as_rows(input, in) || !as_rows(out, o) || in.cols % 2 != 0) {
    return false;
  }
  const int64_t M = in.rows;
  const int64_t d = in.cols / 2;
  const uint16_t* src = bits(input);
  uint16_t* dst = bits(out);

  // Split each row into column blocks so a single token still uses every thread.
  // Arbitrary block size, a multiple of 8; tasks of at least 4K elements.
  constexpr int64_t kBlock = 1024;
  const int64_t nblk = (d + kBlock - 1) / kBlock;
  at::parallel_for(0, M * nblk, 4, [&](int64_t begin, int64_t end) {
    for (int64_t t = begin; t < end; ++t) {
      const int64_t i = t / nblk;
      const int64_t c0 = (t % nblk) * kBlock;
      const int64_t c1 = std::min(d, c0 + kBlock);
      const uint16_t* g = src + i * in.stride;
      const uint16_t* u = g + d;
      uint16_t* y = dst + i * o.stride;
      int64_t c = c0;
      for (; c + 8 <= c1; c += 8) {
        vfloat g0, g1, u0, u1;
        vxe_load_bf16x8(g + c, g0, g1);
        vxe_load_bf16x8(u + c, u0, u1);
        vxe_store_bf16x8(y + c, silu(g0) * u0, silu(g1) * u1);
      }
      for (; c < c1; ++c) {
        float gv = to_f(g[c]);
        y[c] = to_bf(gv / (1.0f + std::exp(-gv)) * to_f(u[c]));
      }
    }
  });
  return true;
}

}  // namespace s390x
