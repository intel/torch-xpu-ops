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

#include <ATen/native/xpu/sycl/MaxPool2dForwardTile.h>
#include <algorithm>

namespace at::native::xpu::max_pool_optimized {
// Check launch requirements independently of the device architecture.
inline bool can_launch(
    size_t work_group_size,
    int subgroup_size = 0,
    size_t local_bytes = 0) {
  const auto* properties =
      at::xpu::getDeviceProperties(at::xpu::current_device());
  const auto& subgroup_sizes = properties->sub_group_sizes;
  return properties->max_work_group_size >= work_group_size &&
      properties->local_mem_size >= local_bytes &&
      (subgroup_size == 0 ||
       std::find(subgroup_sizes.begin(), subgroup_sizes.end(), subgroup_size) !=
           subgroup_sizes.end());
}

template <typename scalar_t = sycl::half>
inline auto unpack_pair(uint32_t word) {
  return vector_cast<float>(
      sycl::bit_cast<memory::aligned_vector<scalar_t, 2>>(word));
}
template <typename scalar_t = sycl::half>
inline uint32_t pack_pair(memory::aligned_vector<float, 2> v) {
  return sycl::bit_cast<uint32_t>(vector_cast<scalar_t>(v));
}
inline int compact_index(int64_t value) {
  return value >= 0 && value <= INT_MAX ? int(value) : -1;
}

template <bool ChannelsLast>
struct PackedForward {
  const sycl::half* input;
  uint32_t* output;
  memory::aligned_vector<int64_t, 2>* indices;
  int height, width;
  at::detail::IntDivider<uint32_t> pairs, columns, rows;

  void operator()(sycl::id<1> item) const {
    const uint32_t pair = item[0];
    if constexpr (ChannelsLast) {
      const auto pixel = pairs.divmod(pair);
      const auto row = columns.divmod(pixel.div);
      const auto batch = rows.divmod(row.div);
      const int spatial = row.mod * 2 + batch.mod * 2 * width;
      const int offset =
          (batch.div * height * width + spatial) * pairs.divisor + pixel.mod;
      output[pair] = reinterpret_cast<const uint32_t*>(input)[offset];
      indices[pair] = {{spatial, spatial}};
    } else {
      const auto col = columns.divmod(pair);
      const auto plane = rows.divmod(col.div);
      const int first_col = int(col.mod) * 4 - 1;
      const int first_row = int(plane.mod) * 2 - 1;
      const auto* base = input + plane.div * height * width;
      auto best = filled<float, 2>(-INFINITY);
      memory::aligned_vector<int64_t, 2> index;
#pragma unroll
      for (int lane = 0; lane < 2; ++lane)
        index[lane] = sycl::max(first_row, 0) * width +
            sycl::max(first_col + lane * 2, 0);
#pragma unroll
      for (int dy = 0; dy < 3; ++dy) {
        const int row = first_row + dy;
        if (row < 0 || row >= height)
          continue;
#pragma unroll
        for (int dx = 0; dx < 3; ++dx) {
#pragma unroll
          for (int lane = 0; lane < 2; ++lane) {
            const int col = first_col + lane * 2 + dx;
            if (col >= 0 && col < width) {
              const float value = base[row * width + col];
              if (value > best[lane] || sycl::isnan(value)) {
                best[lane] = value;
                index[lane] = row * width + col;
              }
            }
          }
        }
      }
      output[pair] = pack_pair(best);
      indices[pair] = index;
    }
  }
};

template <bool ChannelsLast>
void packed_forward(const Tensor& x, const Tensor& v, const Tensor& idx) {
  at::xpu::getCurrentSYCLQueue().parallel_for(
      sycl::range<1>(v.numel() / 2),
      PackedForward<ChannelsLast>{
          reinterpret_cast<const sycl::half*>(x.const_data_ptr<Half>()),
          reinterpret_cast<uint32_t*>(v.mutable_data_ptr<Half>()),
          reinterpret_cast<memory::aligned_vector<int64_t, 2>*>(
              idx.mutable_data_ptr<int64_t>()),
          int(x.size(-2)),
          int(x.size(-1)),
          at::detail::IntDivider<uint32_t>(ChannelsLast ? x.size(-3) / 2 : 1),
          at::detail::IntDivider<uint32_t>(v.size(-1) / (ChannelsLast ? 1 : 2)),
          at::detail::IntDivider<uint32_t>(v.size(-2))});
}

struct WindowPair {
  memory::aligned_vector<sycl::half, 2> values;
  memory::aligned_vector<uint16_t, 2> indices;

  void update(const WindowPair& other) {
#pragma unroll
    for (int lane = 0; lane < 2; ++lane) {
      if (other.values[lane] > values[lane] ||
          sycl::isnan(other.values[lane])) {
        values[lane] = other.values[lane];
        indices[lane] = other.indices[lane];
      }
    }
  }
};

template <int K>
struct LargeForward {
  static constexpr int side = 16;
  static constexpr int lanes = 64 / sizeof(uint32_t);
  static constexpr int group = side * lanes;
  using Pair = memory::aligned_vector<sycl::half, 2>;
  using Indices = memory::aligned_vector<int64_t, 2>;
  const Pair* input;
  Pair* output;
  Indices* indices;
  int width, height, pairs;
  sycl::local_accessor<WindowPair, 1> horizontal;

  template <typename Store>
  static void scan(const WindowPair (&line)[side], Store store) {
    constexpr int radius = K / 2;
    WindowPair prefix[side];
#pragma unroll
    for (int pos = 0; pos < side; ++pos) {
      prefix[pos] = line[pos];
      if (pos % K != 0) {
        prefix[pos] = prefix[pos - 1];
        prefix[pos].update(line[pos]);
      }
      if (pos >= radius && pos < K)
        store(pos - radius, prefix[pos]);
    }
    WindowPair suffix = line[side - 1];
#pragma unroll
    for (int pos = side - 1; pos > 0; --pos) {
      WindowPair earlier = line[pos];
      if (pos != side - 1 && pos % K != K - 1)
        earlier.update(suffix);
      suffix = earlier;
      if (pos + radius < side) {
        constexpr int last = side - 1;
        int end = sycl::min(last, pos + K - 1);
        if (pos / K != end / K)
          earlier.update(prefix[end]);
        store(pos + radius, earlier);
      }
    }
  }

  void operator()(sycl::nd_item<1> item) const {
    const int line_id = item.get_local_id(0) / lanes;
    const int lane = item.get_local_id(0) % lanes;
    const int tile_count = pairs / lanes;
    const int batch = item.get_group(0) / tile_count;
    const int pair = (item.get_group(0) % tile_count) * lanes + lane;
    const int base = batch * height * width * pairs + pair;
    WindowPair line[side];
    if (line_id < height) {
#pragma unroll
      for (int pos = 0; pos < side; ++pos) {
        const int pixel = line_id * width + sycl::min(pos, width - 1);
        line[pos] = {input[base + pixel * pairs], filled<uint16_t, 2>(pixel)};
      }
      scan(line, [&](int column, WindowPair value) {
        horizontal[(line_id * side + column) * lanes + lane] = value;
      });
    }
    sycl::group_barrier(item.get_group());
    if (line_id < width) {
#pragma unroll
      for (int pos = 0; pos < side; ++pos)
        line[pos] = horizontal
            [(sycl::min(pos, height - 1) * side + line_id) * lanes + lane];
      scan(line, [&](int row, WindowPair value) {
        if (row < height) {
          const int dest = base + (row * width + line_id) * pairs;
          output[dest] = value.values;
          indices[dest] = vector_cast<int64_t>(value.indices);
        }
      });
    }
  }
};

template <int K>
inline bool large_launch(const Tensor& x, const Tensor& v, const Tensor& idx) {
  using Kernel = LargeForward<K>;
  const int pairs = x.size(1) / 2;
  constexpr int entries = Kernel::side * Kernel::group;
  if (x.size(2) > Kernel::side || x.size(3) > Kernel::side ||
      pairs % Kernel::lanes ||
      !can_launch(Kernel::group, 0, entries * sizeof(WindowPair)))
    return false;
  at::xpu::getCurrentSYCLQueue().submit([&](sycl::handler& handler) {
    sycl::local_accessor<WindowPair, 1> horizontal(entries, handler);
    handler.parallel_for(
        sycl::nd_range<1>(
            x.size(0) * (pairs / Kernel::lanes) * Kernel::group, Kernel::group),
        Kernel{
            reinterpret_cast<const typename Kernel::Pair*>(
                x.const_data_ptr<Half>()),
            reinterpret_cast<typename Kernel::Pair*>(
                v.mutable_data_ptr<Half>()),
            reinterpret_cast<typename Kernel::Indices*>(
                idx.mutable_data_ptr<int64_t>()),
            int(x.size(3)),
            int(x.size(2)),
            pairs,
            horizontal});
  });
  return true;
}

template <typename scalar_t, int K, int P, int CB, int XB>
struct BlockBackward {
  const uint32_t* go;
  const int64_t* idx;
  uint32_t* gi;
  int H, W, OH, OW, C, CS, XT, YT, CT;
  at::detail::IntDivider<uint32_t> dct, dxt, dyt;
  sycl::local_accessor<int, 1> li;
  void operator()(sycl::nd_item<1> it) const {
    uint32_t g = it.get_group(0), tmp = dct.div(g);
    int cb = (g - tmp * CT) * CB;
    g = tmp;
    tmp = dxt.div(g);
    int xb = (g - tmp * XT) * XB;
    g = tmp;
    tmp = dyt.div(g);
    int yb = g - tmp * YT, n = tmp;
    constexpr int NH = K == 2 ? 1 : 2, NW = K == 2 ? XB : XB + 1,
                  DELTA = (K == 3 && P == 0) ? -1 : 0;
    for (int j = it.get_local_id(0); j < XB * CB; j += 256) {
      int c = j / XB, xx = j % XB, pw = xb + DELTA + xx;
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        int ph = yb + DELTA + h;
        li[(h * NW + xx) * (CB + 1) + c] =
            (cb + c < C * 2 && ph >= 0 && ph < OH && pw >= 0 && pw < OW)
            ? compact_index(idx[((n * C * 2 + cb + c) * OH + ph) * OW + pw])
            : -1;
      }
    }
    if constexpr (K == 3) {
      int c = it.get_local_id(0);
      if (c < CB) {
        int pw = xb + DELTA + XB;
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          int ph = yb + DELTA + h;
          li[(h * NW + XB) * (CB + 1) + c] =
              (cb + c < C * 2 && ph >= 0 && ph < OH && pw >= 0 && pw < OW)
              ? compact_index(idx[((n * C * 2 + cb + c) * OH + ph) * OW + pw])
              : -1;
        }
      }
    }
    sycl::group_barrier(it.get_group());
    for (int j = it.get_local_id(0); j < XB * CB / 2; j += 256) {
      int c = j % (CB / 2) * 2, xx = j / (CB / 2), pwbase = xb + xx,
          iy = yb * 2, ix = pwbase * 2;
      if (cb + c < C * 2 && ix < W) {
        memory::aligned_vector<float, 2> acc[4] = {
            filled<float, 2>(0),
            filled<float, 2>(0),
            filled<float, 2>(0),
            filled<float, 2>(0)};
#pragma unroll
        for (int hh = 0; hh < NH; ++hh) {
#pragma unroll
          for (int ww = 0; ww < NH; ++ww) {
            int ph = yb + DELTA + hh, pw = pwbase + DELTA + ww;
            if (ph >= 0 && ph < OH && pw >= 0 && pw < OW) {
              auto val = unpack_pair<scalar_t>(
                  go[((n * OH + ph) * OW + pw) * CS + (cb + c) / 2]);
              int a = (hh * NW + xx + ww) * (CB + 1) + c;
              int i0 = li[a], i1 = li[a + 1];
#pragma unroll
              for (int dy = 0; dy < 2; ++dy) {
#pragma unroll
                for (int dx = 0; dx < 2; ++dx) {
                  if (K == 2 ||
                      ((P == 1 ? (hh == 0 || dy == 1) : (hh == 1 || dy == 0)) &&
                       (P == 1 ? (ww == 0 || dx == 1)
                               : (ww == 1 || dx == 0)))) {
                    int target = (iy + dy) * W + ix + dx;
                    if (i0 == target)
                      acc[dy * 2 + dx][0] += val[0];
                    if (i1 == target)
                      acc[dy * 2 + dx][1] += val[1];
                  }
                }
              }
            }
          }
        }
#pragma unroll
        for (int dy = 0; dy < 2; ++dy) {
#pragma unroll
          for (int dx = 0; dx < 2; ++dx)
            if (iy + dy < H && ix + dx < W)
              gi[((n * H + iy + dy) * W + ix + dx) * C + (cb + c) / 2] =
                  pack_pair<scalar_t>(acc[dy * 2 + dx]);
        }
      }
    }
  }
};
template <typename scalar_t, int K, int P, int CB, int XB>
void block_launch_impl(
    const at::Tensor& x,
    const at::Tensor& v,
    const at::Tensor& idx,
    const at::Tensor& out) {
  int H = x.size(2), W = x.size(3), C = x.size(1) / 2, OH = v.size(2),
      OW = v.size(3), XT = (W + 2 * XB - 1) / (2 * XB), YT = (H + 1) / 2,
      CT = (C * 2 + CB - 1) / CB;
  auto& q = c10::xpu::getCurrentXPUStream().queue();
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<int, 1> li((K == 2 ? XB : 2 * (XB + 1)) * (CB + 1), h);
    h.parallel_for(
        sycl::nd_range<1>(x.size(0) * XT * YT * CT * 256, 256),
        BlockBackward<scalar_t, K, P, CB, XB>{
            (const uint32_t*)v.data_ptr(),
            idx.data_ptr<int64_t>(),
            (uint32_t*)out.data_ptr(),
            H,
            W,
            OH,
            OW,
            C,
            int(v.stride(3) / 2),
            XT,
            YT,
            CT,
            at::detail::IntDivider<uint32_t>(CT),
            at::detail::IntDivider<uint32_t>(XT),
            at::detail::IntDivider<uint32_t>(YT),
            li});
  });
}
template <typename scalar_t, int K, int P>
bool block_launch(
    const at::Tensor& x,
    const at::Tensor& v,
    const at::Tensor& idx,
    const at::Tensor& out) {
  constexpr int channel_tile = 64;
  const int column_tile = x.size(3) <= 16 ? 8 : (x.size(3) <= 32 ? 16 : 32);
  const size_t local_bytes = (K == 2 ? column_tile : 2 * (column_tile + 1)) *
      (channel_tile + 1) * sizeof(int);
  if (!can_launch(256, 0, local_bytes))
    return false;
  if (x.size(3) <= 16)
    block_launch_impl<scalar_t, K, P, channel_tile, 8>(x, v, idx, out);
  else if (x.size(3) <= 32)
    block_launch_impl<scalar_t, K, P, channel_tile, 16>(x, v, idx, out);
  else
    block_launch_impl<scalar_t, K, P, channel_tile, 32>(x, v, idx, out);
  return true;
}

} // namespace at::native::xpu::max_pool_optimized
