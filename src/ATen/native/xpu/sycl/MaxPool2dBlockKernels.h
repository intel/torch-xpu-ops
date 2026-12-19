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
#include <ATen/ops/empty.h>
#include <ATen/xpu/XPUContext.h>
#include <sycl/ext/oneapi/weak_object.hpp>
#include <algorithm>
#include <optional>

namespace at::native::xpu::max_pool_optimized {

template <int Rows>
static inline auto load_block(
    const uint32_t* base,
    int height,
    int pitch,
    int column,
    int row) {
  memory::aligned_vector<uint32_t, Rows> result;
#pragma unroll
  for (int offset = 0; offset < Rows; ++offset) {
    const int pixel = row + offset;
    result[offset] = pixel >= 0 && pixel < height
        ? base[int64_t(pixel) * pitch + column]
        : 0;
  }
  return result;
}

static inline auto load_indices(
    const uint64_t* base,
    int pixels,
    int pixel,
    int channel) {
  memory::aligned_vector<uint64_t, 4> result;
#pragma unroll
  for (int offset = 0; offset < 4; ++offset) {
    const int pos = pixel + offset;
    result[offset] =
        pos >= 0 && pos < pixels ? base[int64_t(channel) * pixels + pos] : 0;
  }
  return result;
}

template <int Rows>
static inline void store_gradient(
    uint32_t* base,
    int channels,
    int rows,
    int pair,
    int row,
    memory::aligned_vector<uint32_t, Rows> values) {
#pragma unroll
  for (int offset = 0; offset < Rows; ++offset) {
    if (row + offset < rows)
      base[int64_t(row + offset) * channels + pair] = values[offset];
  }
}

template <typename Kernel, int GroupSize, int SubgroupSize = 16>
static bool has_block_image(const sycl::queue& queue) {
  struct Entry {
    sycl::ext::oneapi::weak_object<sycl::context> context;
    sycl::device device;
    bool supported;
  };
  static thread_local std::optional<Entry> last;
  auto context = queue.get_context();
  auto device = queue.get_device();
  if (last && last->device == device && last->context.try_lock() == context)
    return last->supported;
  auto sizes = device.get_info<sycl::info::device::sub_group_sizes>();
  constexpr auto state = sycl::bundle_state::executable;
  auto id = sycl::get_kernel_id<Kernel>();
  bool supported =
      std::find(sizes.begin(), sizes.end(), SubgroupSize) != sizes.end() &&
      sycl::has_kernel_bundle<state>(context, {device}, {id});
  if (supported) {
    auto kernel =
        sycl::get_kernel_bundle<state>(context, {device}, {id}).get_kernel(id);
    supported = kernel.template get_info<
                    sycl::info::kernel_device_specific::work_group_size>(
                    device) >= GroupSize;
  }
  last.emplace(Entry{context, device, supported});
  return supported;
}

template <typename scalar_t>
struct BackwardNonoverlap {
  const uint64_t* idx;
  const uint32_t* go;
  uint32_t* gi;
  int H, W, OH, OW, C, CS, CT, XT, count;
  at::detail::IntDivider<uint32_t> dc, dx, dy;
  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    const int id = it.get_group_linear_id();
    const int q = dc.div(id), cb = (id - q * CT) * 32;
    const int pair = cb / 2 + it.get_sub_group().get_local_linear_id();
    const int r = dx.div(q), px = (q - r * XT) * 4;
    const int n = dy.div(r), ph = r - n * OH, HW = OH * OW,
              pbase = ph * OW + px;
    uint32_t indices[4][2];
#pragma unroll
    for (int parity = 0; parity < 2; ++parity) {
      auto raw =
          load_indices(idx + int64_t(n) * C * HW, HW, pbase, 2 * pair + parity);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        indices[j][parity] = raw[j] <= UINT_MAX ? uint32_t(raw[j]) : UINT_MAX;
    }
    auto values =
        load_block<4>(go + int64_t(n) * HW * (CS / 2), HW, CS / 2, pair, pbase);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      auto v = sycl::bit_cast<memory::aligned_vector<scalar_t, 2>>(values[j]);
#pragma unroll
      for (int c = 0; c < 2; ++c)
        v[c] = scalar_t(float(v[c]) + 0.f);
      values[j] = sycl::bit_cast<uint32_t>(v);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int w = 0; w < 2; ++w) {
        memory::aligned_vector<uint32_t, 4> packed;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int target = (ph * 2 + h) * W + (px + j) * 2 + w;
          const uint32_t mask = (indices[j][0] == target ? 0xffffu : 0u) |
              (indices[j][1] == target ? 0xffff0000u : 0u);
          packed[j] = values[j] & mask;
        }
        store_gradient(
            gi + ((n * H + ph * 2 + h) * W + w) * (C / 2),
            C,
            OW,
            pair,
            px,
            packed);
      }
    }
  }
};
template <typename scalar_t>
void nonoverlap_launch(
    const Tensor& x,
    const Tensor& v,
    const Tensor& idx,
    const Tensor& out) {
  const int C = x.size(1), CT = (C + 31) / 32, XT = (v.size(3) + 3) / 4,
            count = x.size(0) * v.size(2) * CT * XT;
  sycl_kernel_submit(
      int64_t(count) * 16,
      16,
      c10::xpu::getCurrentXPUStream().queue(),
      BackwardNonoverlap<scalar_t>{
          reinterpret_cast<const uint64_t*>(idx.data_ptr()),
          reinterpret_cast<const uint32_t*>(v.data_ptr()),
          reinterpret_cast<uint32_t*>(out.data_ptr()),
          int(x.size(2)),
          int(x.size(3)),
          int(v.size(2)),
          int(v.size(3)),
          C,
          int(v.stride(3)),
          CT,
          XT,
          count,
          at::detail::IntDivider<uint32_t>(CT),
          at::detail::IntDivider<uint32_t>(XT),
          at::detail::IntDivider<uint32_t>(v.size(2))});
}
template <typename scalar_t, int K, int P, bool WholeRow = false>
struct BackwardTile {
  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<16>};
  }
  static constexpr int columns = 8;
  static constexpr int halo = WholeRow ? 1 : 0;
  static constexpr int tiles = WholeRow ? columns + 1 : columns - 1;
  static_assert(!WholeRow || (K == 3 && P == 0));
  const uint64_t* idx;
  const uint32_t* go;
  uint32_t* gi;
  int H, W, OH, OW, C, CS, CT;
  at::detail::IntDivider<uint32_t> dc;
  void operator()(sycl::nd_item<3> it) const {
    const int id = it.get_group(2);
    const int q = WholeRow ? 0 : dc.div(id);
    const int cb = (id - q * CT) * 32, px = q * tiles;
    const int pair = cb / 2 + it.get_sub_group().get_local_linear_id();
    const int n = it.get_group(0), yb = it.get_group(1);
    const int HW = OH * OW;
    constexpr int D = K == 3 && P == 0 ? -1 : 0;
    // Explicit initialization avoids copying zero arrays from constant memory.
    float overlap[tiles][2];
    scalar_t partial[4][tiles][2];
#pragma unroll
    for (int pp = 0; pp < tiles; ++pp) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        overlap[pp][c] = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k)
          partial[k][pp][c] = scalar_t(0);
      }
    }
#pragma unroll
    for (int hh = 0; hh < (K == 2 ? 1 : 2); ++hh) {
      const int ph = yb + D + hh;
      if (ph >= 0 && ph < OH) {
        const int pw = px + D, pbase = ph * OW + pw + halo;
        uint16_t indices[tiles + 1][2];
        uint32_t values[tiles + 1];
        if constexpr (WholeRow) {
          values[0] = values[tiles] = 0;
#pragma unroll
          for (int c = 0; c < 2; ++c)
            indices[0][c] = indices[tiles][c] = 65535;
        }
#pragma unroll
        for (int block = 0; block < 2; ++block) {
#pragma unroll
          for (int parity = 0; parity < 2; ++parity) {
            auto raw = load_indices(
                idx + int64_t(n) * C * HW,
                HW,
                pbase + block * 4,
                2 * pair + parity);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int column = pw + halo + block * 4 + j;
              indices[halo + block * 4 + j][parity] =
                  column >= 0 && column < OW && raw[j] < 65535
                  ? uint16_t(raw[j])
                  : uint16_t(65535);
            }
          }
        }
        auto loaded_values = load_block<8>(
            go + int64_t(n) * HW * (CS / 2), HW, CS / 2, pair, pbase);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          values[j + halo] = loaded_values[j];
#pragma unroll
        for (int ww = 0; ww < (K == 2 ? 1 : 2); ++ww) {
#pragma unroll
          for (int pp = 0; pp < tiles; ++pp) {
            auto v = sycl::bit_cast<memory::aligned_vector<scalar_t, 2>>(
                values[pp + ww]);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
              for (int w = 0; w < 2; ++w) {
                if (K == 2 ||
                    ((P == 1 ? (hh == 0 || h == 1) : (hh == 1 || h == 0)) &&
                     (P == 1 ? (ww == 0 || w == 1) : (ww == 1 || w == 0)))) {
                  const uint16_t target = (yb * 2 + h) * W + (px + pp) * 2 + w;
#pragma unroll
                  for (int c = 0; c < 2; ++c) {
                    const scalar_t add =
                        indices[pp + ww][c] == target ? v[c] : scalar_t(0);
                    if (K == 3 && h * 2 + w == (P == 1 ? 3 : 0))
                      overlap[pp][c] += float(add);
                    else
                      partial[h * 2 + w][pp][c] += add;
                  }
                }
              }
            }
          }
        }
      }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (yb * 2 + h < H) {
#pragma unroll
        for (int w = 0; w < 2; ++w) {
          auto* base = gi + ((n * H + yb * 2 + h) * W + w) * (C / 2);
          memory::aligned_vector<uint32_t, 8> packed{};
#pragma unroll
          for (int pp = 0; pp < tiles; ++pp) {
            memory::aligned_vector<scalar_t, 2> v;
#pragma unroll
            for (int c = 0; c < 2; ++c)
              v[c] = K == 3 && h * 2 + w == (P == 1 ? 3 : 0)
                  ? scalar_t(overlap[pp][c])
                  : partial[h * 2 + w][pp][c];
            if (pp < columns) {
              packed[pp] = sycl::bit_cast<uint32_t>(v);
            } else if (2 * (px + pp) + w < W) {
              base[(px + pp) * C + pair] = sycl::bit_cast<uint32_t>(v);
            }
          }
          store_gradient(
              base,
              C,
              sycl::min((W + 1 - w) / 2, px + tiles),
              pair,
              px,
              packed);
        }
      }
    }
  }
};
template <typename scalar_t, int K, int P, bool WholeRow = false>
bool backward_tile_impl(
    const Tensor& x,
    const Tensor& v,
    const Tensor& idx,
    const Tensor& out) {
  const int C = x.size(1), CT = (C + 31) / 32,
            XT = WholeRow ? 1 : (x.size(3) + 13) / 14, YT = (x.size(2) + 1) / 2;
  using Kernel = BackwardTile<scalar_t, K, P, WholeRow>;
  auto& queue = at::xpu::getCurrentXPUStream().queue();
  if (!has_block_image<Kernel, 16>(queue))
    return false;
  sycl_kernel_submit(
      sycl::range<3>(x.size(0), YT, int64_t(CT) * XT * 16),
      sycl::range<3>(1, 1, 16),
      queue,
      Kernel{
          reinterpret_cast<const uint64_t*>(idx.data_ptr()),
          reinterpret_cast<const uint32_t*>(v.data_ptr()),
          reinterpret_cast<uint32_t*>(out.data_ptr()),
          int(x.size(2)),
          int(x.size(3)),
          int(v.size(2)),
          int(v.size(3)),
          C,
          int(v.stride(3)),
          CT,
          at::detail::IntDivider<uint32_t>(CT)});
  return true;
}

struct CompactIndex {
  const uint64_t* src;
  uint16_t* dst;
  int count, C, CP, HW, W;
  at::detail::IntDivider<uint32_t> channel_tiles, pixel_tiles;

  uint8_t encode(uint64_t index, int pixel) const {
    const uint32_t delta = uint32_t(index) + W + 1 - pixel;
    return index < uint32_t(HW) && delta <= uint32_t(2 * W + 2) ? uint8_t(delta)
                                                                : uint8_t(255);
  }

  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    const int id =
        it.get_group_linear_id() * 8 + it.get_sub_group().get_group_linear_id();
    if (id >= count)
      return;
    const int t = channel_tiles.div(id),
              cb = (id - t * channel_tiles.divisor) * 32;
    const int n = pixel_tiles.div(t), p0 = (t - n * pixel_tiles.divisor) * 4;
    const int channel = cb + int(it.get_sub_group().get_local_linear_id()) * 2;
    if (channel >= C)
      return;
#pragma unroll
    for (int offset = 0; offset < 4; ++offset) {
      const int pixel = p0 + offset;
      if (pixel >= HW)
        break;
      memory::aligned_vector<uint8_t, 2> codes;
#pragma unroll
      for (int parity = 0; parity < 2; ++parity) {
        const auto index =
            src[(int64_t(n) * C + channel + parity) * HW + pixel];
        codes[parity] = encode(index, pixel);
      }
      dst[(n * HW + pixel) * (CP / 2) + channel / 2] =
          sycl::bit_cast<uint16_t>(codes);
    }
  }
};
template <typename scalar_t>
struct CompactBackward {
  const memory::aligned_vector<scalar_t, 8>* go;
  const memory::aligned_vector<uint8_t, 8>* idx;
  memory::aligned_vector<scalar_t, 8>* gi;
  int CS, CP, count, H, W;
  at::detail::IntDivider<uint32_t> channel_vectors, tile_columns, tile_rows;
  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    const int i = it.get_global_linear_id();
    if (i < count) {
      const int tile = channel_vectors.div(i),
                c = i - tile * channel_vectors.divisor;
      const int row = tile_columns.div(tile), n = tile_rows.div(row);
      const int x = (tile - row * tile_columns.divisor) * 2,
                y = (row - n * tile_rows.divisor) * 2;
      memory::aligned_vector<float, 8> acc[4]{};
#pragma unroll
      for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const int py = y + h - 1, px = x + w - 1;
          if (py >= 0 && py < H && px >= 0 && px < W) {
            const int pix = (n * H + py) * W + px;
            const auto ids = idx[pix * (CP / 8) + c];
            const auto val = go[pix * CS + c];
#pragma unroll
            for (int dy = 0; dy < 2; ++dy) {
#pragma unroll
              for (int dx = 0; dx < 2; ++dx) {
                if (h >= dy && h <= dy + 2 && w >= dx && w <= dx + 2) {
#pragma unroll
                  for (int j = 0; j < 8; ++j)
                    if (ids[j] == (dy + 2 - h) * W + dx + 2 - w)
                      acc[dy * 2 + dx][j] += float(val[j]);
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
          if (y + dy < H && x + dx < W)
            gi[((n * H + y + dy) * W + x + dx) * channel_vectors.divisor + c] =
                vector_cast<scalar_t>(acc[dy * 2 + dx]);
      }
    }
  }
};
template <typename scalar_t>
bool compact_backward_launch(
    const Tensor& x,
    const Tensor& v,
    const Tensor& idx,
    const Tensor& out) {
  const int C = x.size(1), H = x.size(2), W = x.size(3), HW = H * W;
  constexpr auto alignment = alignof(memory::aligned_vector<scalar_t, 8>);
  if (C % 8 || v.stride(3) % 8 || 2 * W + 2 >= 255 || x.sizes() != v.sizes() ||
      reinterpret_cast<uintptr_t>(v.const_data_ptr()) % alignment ||
      reinterpret_cast<uintptr_t>(out.const_data_ptr()) % alignment)
    return false;
  const int CP = (C + 63) / 64 * 64;
  auto& q = at::xpu::getCurrentXPUStream().queue();
  if (x.size(0) * HW > INT_MAX / CP || !has_block_image<CompactIndex, 128>(q) ||
      !has_block_image<CompactBackward<scalar_t>, 256>(q))
    return false;
  const int count = x.size(0) * ((HW + 3) / 4) * ((C + 31) / 32);
  auto tmp = at::empty({x.size(0) * HW * CP}, v.options().dtype(at::kByte));
  if (reinterpret_cast<uintptr_t>(tmp.const_data_ptr()) %
      alignof(memory::aligned_vector<uint8_t, 8>))
    return false;
  sycl_kernel_submit(
      (int64_t(count) + 7) / 8 * 128,
      128,
      q,
      CompactIndex{
          reinterpret_cast<const uint64_t*>(idx.data_ptr()),
          reinterpret_cast<uint16_t*>(tmp.data_ptr()),
          count,
          C,
          CP,
          HW,
          W,
          at::detail::IntDivider<uint32_t>((C + 31) / 32),
          at::detail::IntDivider<uint32_t>((HW + 3) / 4)});
  const int total = x.size(0) * ((H + 1) / 2) * ((W + 1) / 2) * (C / 8);
  sycl_kernel_submit(
      (int64_t(total) + 255) / 256 * 256,
      256,
      q,
      CompactBackward<scalar_t>{
          reinterpret_cast<const memory::aligned_vector<scalar_t, 8>*>(
              v.data_ptr()),
          reinterpret_cast<const memory::aligned_vector<uint8_t, 8>*>(
              tmp.data_ptr()),
          reinterpret_cast<memory::aligned_vector<scalar_t, 8>*>(
              out.data_ptr()),
          int(v.stride(3) / 8),
          CP,
          total,
          H,
          W,
          at::detail::IntDivider<uint32_t>(C / 8),
          at::detail::IntDivider<uint32_t>((W + 1) / 2),
          at::detail::IntDivider<uint32_t>((H + 1) / 2)});
  return true;
}

template <typename scalar_t>
static bool launch_block_backward(
    const Tensor& x,
    const Tensor& v,
    const Tensor& idx,
    const Tensor& out,
    int kernel,
    int stride,
    int padding) {
  const auto channels = x.size(1), height = x.size(2), width = x.size(3);
  if (stride == 1)
    return kernel == 3 && padding == 1 &&
        compact_backward_launch<scalar_t>(x, v, idx, out);
  if (channels % 32 || width < 2)
    return false;
  using Row = BackwardTile<scalar_t, 3, 0, true>;
  if (kernel == 3 && padding == 0 && v.size(3) <= Row::columns &&
      width <= Row::tiles * 2)
    return backward_tile_impl<scalar_t, 3, 0, true>(x, v, idx, out);
  if (kernel == 2) {
    if (height % 2 == 0 && width % 2 == 0 &&
        has_block_image<BackwardNonoverlap<scalar_t>, 16>(
            at::xpu::getCurrentXPUStream().queue())) {
      nonoverlap_launch<scalar_t>(x, v, idx, out);
      return true;
    }
    return backward_tile_impl<scalar_t, 2, 0>(x, v, idx, out);
  }
  if (padding == 0)
    return backward_tile_impl<scalar_t, 3, 0>(x, v, idx, out);
  return backward_tile_impl<scalar_t, 3, 1>(x, v, idx, out);
}

inline bool try_block_backward(
    const Tensor& x,
    const Tensor& v,
    const Tensor& idx,
    const Tensor& out,
    int kernel,
    int stride,
    int padding) {
  if (reinterpret_cast<uintptr_t>(idx.const_data_ptr()) % alignof(uint64_t))
    return false;
  if (x.scalar_type() == kHalf)
    return launch_block_backward<sycl::half>(
        x, v, idx, out, kernel, stride, padding);
  return launch_block_backward<c10::BFloat16>(
      x, v, idx, out, kernel, stride, padding);
}

} // namespace at::native::xpu::max_pool_optimized
