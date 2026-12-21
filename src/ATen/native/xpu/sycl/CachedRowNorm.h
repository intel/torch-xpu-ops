/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#pragma once

#include <ATen/native/xpu/sycl/Loops.h>
#include <ATen/native/xpu/sycl/MemoryAccessUtils.h>
#include <comm/SYCLContext.h>
#include <comm/XPUMathCompat.h>

namespace at::native::xpu::row_norm {

enum class Layout { RowMajor, Transposed, ChannelAffine };

inline bool aligned(const Tensor& t) {
  return reinterpret_cast<uintptr_t>(t.const_data_ptr()) % 16 == 0;
}

// K counts eight-element vectors cached per work-item. L is the number
// of adjacent lanes sharing a row, or zero for a whole work-group.
// All lanes participate in both reductions, including masked tail rows.
template <typename T, int K, int L, Layout layout = Layout::RowMajor>
struct CachedRowNormFunctor {
  static constexpr bool Group = layout == Layout::ChannelAffine;
  static constexpr bool Transposed = layout == Layout::Transposed;
  static_assert(L == 0 || (L <= 32 && (L & (L - 1)) == 0));
  using V = memory::aligned_vector<T, 8>;
  const V* x;
  const V* w;
  const V* b;
  V* y;
  using Stat = std::conditional_t<Group, T, float>;
  Stat* mean;
  Stat* rstd;
  int groups;
  int spatial_shift;
  int64_t pitch;
  int64_t rows;
  int cols;
  float eps;

  SYCL_REQD_SUB_GROUP_SIZE(32)
  void operator()(sycl::nd_item<1> it) const {
    const int step = L ? L : it.get_local_range(0);
    const int tid = it.get_local_id(0);
    const int lane = L ? tid % step : tid;
    const int64_t row = L ? it.get_global_id(0) / step : it.get_group(0);
    // Only packed subgroups can have a partial final group.
    const bool live = L == 0 || L == 32 || row < rows;
    auto reduce = [&](float v) {
      if constexpr (L == 0)
        return sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>());
      else if constexpr (L == 32)
        return sycl::reduce_over_group(
            it.get_sub_group(), v, sycl::plus<float>());
      else {
#pragma unroll
        for (int mask = L / 2; mask; mask /= 2)
          v += sycl::permute_group_by_xor(it.get_sub_group(), v, mask);
        return v;
      }
    };
    V data[K];
    // Pre-scale by a power of two to bound the sum for large bfloat16 inputs.
    float sum = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      int j = lane + step * k;
      if (live && j < cols) {
        if constexpr (Transposed) {
          const int64_t base = (row / pitch) * pitch * cols * 8 + row % pitch;
#pragma unroll
          for (int i = 0; i < 8; ++i)
            data[k].val[i] =
                reinterpret_cast<const T*>(x)[base + (8 * j + i) * pitch];
        } else {
          data[k] = x[row * pitch + j];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
          sum += float(data[k].val[i]) * (1.f / 4096);
      }
    }
    float total = reduce(sum);
    float denom = float(cols * 8) * (1.f / 4096);
    float approx = total / denom;
    // Correct the reciprocal estimate and use the same rounded mean throughout.
    float error = sycl::fma(-approx, denom, total);
    float mu = sycl::fma(error, 1.f / denom, approx);
    float ss = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      if (live && lane + step * k < cols) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float d = float(data[k].val[i]) - mu;
          ss += d * d;
        }
      }
    }
    float var = reduce(ss) / float(cols * 8);
    float inv = c10::xpu::compat::rsqrt(var + eps);
    if (live && lane == 0) {
      mean[row] = mu;
      rstd[row] = inv;
    }
#pragma unroll
    for (int k = 0; k < K; ++k) {
      int j = lane + step * k;
      if (live && j < cols) {
        V gamma, beta, out;
        if constexpr (Group) {
          // Each group starts at a channel boundary in contiguous NCHW.
          const int group_start = (row & (groups - 1)) * cols * 8;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int ch = (group_start + j * 8 + i) >> spatial_shift;
            gamma.val[i] = reinterpret_cast<const T*>(w)[ch];
            beta.val[i] = reinterpret_cast<const T*>(b)[ch];
          }
        } else {
          gamma = w[j];
          beta = b[j];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          out.val[i] = float(gamma.val[i]) *
                  (inv * (float(data[k].val[i]) - mu))
              + float(beta.val[i]);
        }
        y[row * cols + j] = out;
      }
    }
  }
};

template <typename T, int K, int L, Layout layout = Layout::RowMajor>
void launch(
    const Tensor& x,
    const Tensor& w,
    const Tensor& b,
    Tensor& y,
    Tensor& mean,
    Tensor& rstd,
    int64_t rows,
    int cols,
    float eps,
    int groups = 0,
    int spatial_shift = 0) {
  using Kernel = CachedRowNormFunctor<T, K, L, layout>;
  using V = typename Kernel::V;
  using Stat = typename Kernel::Stat;
  const size_t threads = L ? 32 : ((cols + K * 32 - 1) / (K * 32)) * 32;
  const size_t num_groups = L ? (rows * L + 31) / 32 : rows;
  // Pitch is in vectors for row-major loads and elements for a transpose.
  int64_t pitch = cols;
  if constexpr (Kernel::Transposed) {
    pitch = x.stride(-1);
  } else if constexpr (!Kernel::Group) {
    pitch = x.stride(-2) / 8;
  }
  Kernel fn{
      reinterpret_cast<const V*>(x.const_data_ptr<T>()),
      reinterpret_cast<const V*>(w.const_data_ptr<T>()),
      reinterpret_cast<const V*>(b.const_data_ptr<T>()),
      reinterpret_cast<V*>(y.data_ptr<T>()),
      mean.data_ptr<Stat>(),
      rstd.data_ptr<Stat>(),
      groups,
      spatial_shift,
      pitch,
      rows,
      cols,
      eps};
  sycl_kernel_submit(
      sycl::range<1>(num_groups * threads),
      sycl::range<1>(threads),
      getCurrentXPUStream(),
      fn);
}

} // namespace at::native::xpu::row_norm
