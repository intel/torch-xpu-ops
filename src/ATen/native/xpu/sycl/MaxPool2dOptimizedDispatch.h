/*
 * Copyright 2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#pragma once

#include <ATen/native/Pool.h>
#include <ATen/native/xpu/sycl/MaxPool2dOrdinaryKernels.h>

#ifdef __linux__
#include <ATen/native/xpu/sycl/MaxPool2dBlockKernels.h>
#endif

namespace at::native::xpu::max_pool_optimized {

inline bool parameters(
    at::IntArrayRef k,
    at::IntArrayRef s,
    at::IntArrayRef p,
    at::IntArrayRef d,
    int& K,
    int& S,
    int& P) {
  if (k.empty() || p.empty() || d.empty() || k.size() > 2 || s.size() > 2 ||
      p.size() > 2 || d.size() > 2)
    return false;
  if ((k.size() == 2 && k[0] != k[1]) || (s.size() == 2 && s[0] != s[1]) ||
      (p.size() == 2 && p[0] != p[1]) || d[0] != 1 ||
      (d.size() == 2 && d[1] != 1))
    return false;
  if (k[0] > 13 || k[0] < 1 || p[0] < 0 || p[0] > 6 ||
      (!s.empty() && (s[0] < 1 || s[0] > 2)))
    return false;
  K = k[0];
  S = s.empty() ? K : s[0];
  P = p[0];
  return (S == 2 &&
          ((K == 1 && P == 0) || (K == 2 && P == 0) ||
           (K == 3 && (P == 0 || P == 1)))) ||
      (S == 1 && (K == 3 || K == 5 || K == 9 || K == 13) && P == K / 2);
}
inline bool supports_output_shape(
    const Tensor& input,
    const Tensor& output,
    int kernel,
    int stride,
    int padding,
    bool ceil_mode) {
  if (!ceil_mode || stride == 1)
    return true;
  for (int dim : {-2, -1}) {
    if (output.size(dim) !=
        pooling_output_shape<int64_t>(
            input.size(dim), kernel, padding, stride, 1, false))
      return false;
  }
  return true;
}
inline bool forward(
    const at::Tensor& x,
    const at::Tensor& v,
    const at::Tensor& idx,
    at::IntArrayRef k,
    at::IntArrayRef s,
    at::IntArrayRef p,
    at::IntArrayRef d,
    bool ceil_mode) {
  int K, S, P;
  if ((x.dim() != 4 && x.dim() != 3) || x.scalar_type() != at::kHalf ||
      v.scalar_type() != at::kHalf || idx.scalar_type() != at::kLong ||
      !x.numel() || !v.numel() || x.numel() > INT_MAX || v.numel() > INT_MAX ||
      idx.sizes() != v.sizes() || !parameters(k, s, p, d, K, S, P) ||
      !supports_output_shape(x, v, K, S, P, ceil_mode))
    return false;
  if (reinterpret_cast<uintptr_t>(x.data_ptr()) % 4 ||
      reinterpret_cast<uintptr_t>(v.data_ptr()) % 4 ||
      reinterpret_cast<uintptr_t>(idx.data_ptr()) % 16)
    return false;
  bool nhwc = x.dim() == 4 && x.is_contiguous(at::MemoryFormat::ChannelsLast) &&
      v.is_contiguous(at::MemoryFormat::ChannelsLast) &&
      idx.is_contiguous(at::MemoryFormat::ChannelsLast);
  if (K == 3 && S == 2 && P == 1 && v.size(-1) % 2 == 0 && x.is_contiguous() &&
      v.is_contiguous() && idx.is_contiguous()) {
    packed_forward<false>(x, v, idx);
    return true;
  }
  if (!nhwc || x.size(1) % 2)
    return false;
  if (K == 1) {
    packed_forward<true>(x, v, idx);
    return true;
  }
  if (K >= 5) {
    if (v.sizes() != x.sizes())
      return false;
    if (K == 5)
      return large_launch<5>(x, v, idx);
    if (K == 9)
      return large_launch<9>(x, v, idx);
    return large_launch<13>(x, v, idx);
  }
  if (S == 1 && K == 3 &&
      (x.size(2) * x.size(3) >= 65535 || v.sizes() != x.sizes()))
    return false;
  if (!can_launch(128, 16))
    return false;
#ifdef __linux__
  if (try_block_forward(x, v, idx, K, S, P))
    return true;
#endif
  if (S == 1)
    forward_tile_launch<3, 1, 1>(x, v, idx);
  else if (K == 2)
    forward_tile_launch<2, 2, 0>(x, v, idx);
  else if (P == 0)
    forward_tile_launch<3, 2, 0>(x, v, idx);
  else
    forward_tile_launch<3, 2, 1>(x, v, idx);
  return true;
}
template <typename scalar_t>
bool dispatch_backward(
    const Tensor& x,
    const Tensor& v,
    const Tensor& idx,
    const Tensor& out,
    int K,
    int S,
    int P) {
  if (S == 1)
    return false;
  if (K == 2)
    return block_launch<scalar_t, 2, 0>(x, v, idx, out);
  else if (P == 0)
    return block_launch<scalar_t, 3, 0>(x, v, idx, out);
  else
    return block_launch<scalar_t, 3, 1>(x, v, idx, out);
}
inline bool backward(
    const at::Tensor& x,
    const at::Tensor& v,
    const at::Tensor& idx,
    const at::Tensor& out,
    at::IntArrayRef k,
    at::IntArrayRef s,
    at::IntArrayRef p,
    at::IntArrayRef d,
    bool ceil_mode) {
  int K, S, P;
  if (x.dim() != 4 || v.dim() != 4 || idx.dim() != 4 ||
      (x.scalar_type() != at::kHalf && x.scalar_type() != at::kBFloat16) ||
      v.scalar_type() != x.scalar_type() ||
      out.scalar_type() != x.scalar_type() || idx.scalar_type() != at::kLong ||
      !x.numel() || !v.numel() || x.numel() > INT_MAX || v.numel() > INT_MAX ||
      !parameters(k, s, p, d, K, S, P) || K > 3 || K < 2 ||
      !supports_output_shape(x, v, K, S, P, ceil_mode))
    return false;
  int64_t C = x.size(1), H = x.size(2), W = x.size(3), OH = v.size(2),
          OW = v.size(3), CS = v.stride(3);
  if (CS > INT_MAX || C > INT_MAX - 64 || W > INT_MAX - 64 ||
      H * W + W + 1 > INT_MAX || x.size(0) != v.size(0) || C != v.size(1))
    return false;
  if (C % 2 || !x.is_contiguous(at::MemoryFormat::ChannelsLast) ||
      !out.is_contiguous(at::MemoryFormat::ChannelsLast) ||
      !idx.is_contiguous() || idx.sizes() != v.sizes() ||
      out.sizes() != x.sizes() || v.stride(1) != 1 || CS < C || CS % 2 ||
      v.stride(2) != OW * CS || v.stride(0) != OH * OW * CS ||
      (x.size(0) * OH * OW - 1) * CS + C > INT_MAX)
    return false;
  if (reinterpret_cast<uintptr_t>(v.data_ptr()) % 4 ||
      reinterpret_cast<uintptr_t>(out.data_ptr()) % 4)
    return false;
#ifdef __linux__
  if (H * W < 65535 && try_block_backward(x, v, idx, out, K, S, P))
    return true;
#endif
  if (x.scalar_type() == at::kHalf)
    return dispatch_backward<sycl::half>(x, v, idx, out, K, S, P);
  return dispatch_backward<c10::BFloat16>(x, v, idx, out, K, S, P);
}
} // namespace at::native::xpu::max_pool_optimized
