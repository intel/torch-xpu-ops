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

#include <ATen/core/Tensor.h>
#include <ATen/native/xpu/sycl/IntegerDivider.h>
#include <ATen/native/xpu/sycl/MemoryAccessUtils.h>
#include <comm/SYCLContext.h>

namespace at::native::xpu::max_pool_optimized {

template <typename T, int N>
memory::aligned_vector<T, N> filled(T v) {
  memory::aligned_vector<T, N> out;
#pragma unroll
  for (int j = 0; j < N; ++j)
    out[j] = v;
  return out;
}

template <typename D, typename T, int N>
memory::aligned_vector<D, N> vector_cast(memory::aligned_vector<T, N> v) {
  memory::aligned_vector<D, N> out;
#pragma unroll
  for (int j = 0; j < N; ++j)
    out[j] = D(v[j]);
  return out;
}

template <int K, int S, int P, typename BlockLoad = void>
struct ForwardTile {
  const uint32_t* x;
  uint32_t* y;
  int64_t* idx;
  int H, W, OH, OW, C, CT, XT, YT, count;
  at::detail::IntDivider<uint32_t> dc, dx, dy;
  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    const int id =
        it.get_group_linear_id() * 8 + it.get_sub_group().get_group_linear_id();
    if (id >= count)
      return;
    const int lane = it.get_local_linear_id() % 16;
    const int q = dc.div(id), cb = (id - q * CT) * 32, c = cb + lane * 2;
    const int r = dx.div(q), ox = (q - r * XT) * (S == 1 ? 2 : 3);
    const int n = dy.div(r), oy = (r - n * YT) * (S == 1 ? 2 : 1);
    constexpr int NY = S == 1 ? 2 : 1, NX = S == 1 ? 2 : 3;
    memory::aligned_vector<sycl::half, 2> best[NY * NX];
    memory::aligned_vector<int, 2> bi[NY * NX];
#pragma unroll
    for (int yy = 0; yy < NY; ++yy) {
#pragma unroll
      for (int xx = 0; xx < NX; ++xx) {
        best[yy * NX + xx] = filled<sycl::half, 2>(sycl::half(-INFINITY));
        bi[yy * NX + xx] = filled<int, 2>(
            sycl::max((oy + yy) * S - P, 0) * W +
            sycl::max((ox + xx) * S - P, 0));
      }
    }
#pragma unroll
    for (int h = 0; h < K + NY - 1; ++h) {
      const int ih = oy * S - P + h;
      if (ih >= 0 && ih < H) {
        constexpr int Columns = S == 1 ? 4 : 8;
        memory::aligned_vector<uint32_t, Columns> raw;
        if constexpr (!std::is_void_v<BlockLoad>) {
          BlockLoad::load(
              x + ((n * H + ih) * W) * (C / 2), C, W, cb, ox * S - P, raw);
        } else {
#pragma unroll
          for (int w = 0; w < Columns; ++w) {
            const int iw = ox * S - P + w;
            raw[w] = c < C && iw >= 0 && iw < W
                ? x[((n * H + ih) * W + iw) * (C / 2) + c / 2]
                : 0;
          }
        }
#pragma unroll
        for (int w = 0; w < K + (NX - 1) * S; ++w) {
          const int iw = ox * S - P + w;
          if (iw >= 0 && iw < W) {
            auto v =
                sycl::bit_cast<memory::aligned_vector<sycl::half, 2>>(raw[w]);
#pragma unroll
            for (int yy = 0; yy < NY; ++yy) {
#pragma unroll
              for (int xx = 0; xx < NX; ++xx) {
                if (h >= yy && h < yy + K && w >= xx * S && w < xx * S + K) {
#pragma unroll
                  for (int j = 0; j < 2; ++j)
                    if (v[j] > best[yy * NX + xx][j] ||
                        sycl::isnan(float(v[j]))) {
                      best[yy * NX + xx][j] = v[j];
                      bi[yy * NX + xx][j] = ih * W + iw;
                    }
                }
              }
            }
          }
        }
      }
    }
#pragma unroll
    for (int yy = 0; yy < NY; ++yy) {
#pragma unroll
      for (int xx = 0; xx < NX; ++xx)
        if (c < C && oy + yy < OH && ox + xx < OW) {
          const int pos = ((n * OH + oy + yy) * OW + ox + xx) * (C / 2) + c / 2;
          y[pos] = sycl::bit_cast<uint32_t>(best[yy * NX + xx]);
          *reinterpret_cast<memory::aligned_vector<int64_t, 2>*>(
              idx + int64_t(pos) * 2) = vector_cast<int64_t>(bi[yy * NX + xx]);
        }
    }
  }
};
template <int K, int S, int P, typename BlockLoad = void>
void forward_tile_launch(const Tensor& x, const Tensor& v, const Tensor& idx) {
  const int C = x.size(1), CT = (x.size(1) + 31) / 32,
            XT = (v.size(3) + (S == 1 ? 1 : 2)) / (S == 1 ? 2 : 3);
  const int YT = (v.size(2) + (S == 1 ? 1 : 0)) / (S == 1 ? 2 : 1),
            count = x.size(0) * CT * XT * YT;
  c10::xpu::getCurrentXPUStream()
      .queue()
      .parallel_for<ForwardTile<K, S, P, BlockLoad>>(
          sycl::nd_range<1>((int64_t(count) + 7) / 8 * 128, 128),
          ForwardTile<K, S, P, BlockLoad>{
              reinterpret_cast<const uint32_t*>(x.data_ptr()),
              reinterpret_cast<uint32_t*>(v.data_ptr()),
              idx.data_ptr<int64_t>(),
              int(x.size(2)),
              int(x.size(3)),
              int(v.size(2)),
              int(v.size(3)),
              C,
              CT,
              XT,
              YT,
              count,
              at::detail::IntDivider<uint32_t>(CT),
              at::detail::IntDivider<uint32_t>(XT),
              at::detail::IntDivider<uint32_t>(YT)});
}

} // namespace at::native::xpu::max_pool_optimized
