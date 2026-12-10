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

#ifdef __SYCL_DEVICE_ONLY__
using BlockCoord = int __attribute__((ext_vector_type(2)));
using BlockU16x4 = uint16_t __attribute__((ext_vector_type(4)));
using BlockU32x4 = uint32_t __attribute__((ext_vector_type(4)));
using BlockU32x8 = uint32_t __attribute__((ext_vector_type(8)));
extern "C" SYCL_EXTERNAL BlockU32x4
__builtin_IB_subgroup_block_read_flat_u32_m4k16v1(
    intptr_t,
    int,
    int,
    int,
    BlockCoord);
extern "C" SYCL_EXTERNAL BlockU32x8
__builtin_IB_subgroup_block_read_flat_u32_m8k16v1(
    intptr_t,
    int,
    int,
    int,
    BlockCoord);
extern "C" SYCL_EXTERNAL BlockU32x8
__builtin_IB_subgroup_block_read_flat_transpose_u32_k8(
    intptr_t,
    int,
    int,
    int,
    BlockCoord);
extern "C" SYCL_EXTERNAL void __builtin_IB_subgroup_block_write_flat_u32_m4k16v1(
    intptr_t,
    int,
    int,
    int,
    BlockCoord,
    BlockU32x4);
extern "C" SYCL_EXTERNAL void __builtin_IB_subgroup_block_write_flat_u16_m4k16v1(
    intptr_t,
    int,
    int,
    int,
    BlockCoord,
    BlockU16x4);
extern "C" SYCL_EXTERNAL void __builtin_IB_subgroup_block_write_flat_u32_m8k16v1(
    intptr_t,
    int,
    int,
    int,
    BlockCoord,
    BlockU32x8);
#endif

template <int Rows, bool Transpose = false>
static inline auto load_block(
    const void* base,
    int bytes,
    int height,
    int pitch,
    int column,
    int row) {
  using Result = memory::aligned_vector<uint32_t, Rows>;
#ifdef __SYCL_DEVICE_ONLY__
  const auto address = reinterpret_cast<intptr_t>(base);
  const BlockCoord coord{column, row};
  if constexpr (Transpose) {
    static_assert(Rows == 8);
    return sycl::bit_cast<Result>(
        __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(
            address, bytes - 1, height - 1, pitch - 1, coord));
  } else if constexpr (Rows == 4) {
    return sycl::bit_cast<Result>(
        __builtin_IB_subgroup_block_read_flat_u32_m4k16v1(
            address, bytes - 1, height - 1, pitch - 1, coord));
  } else {
    static_assert(Rows == 8);
    return sycl::bit_cast<Result>(
        __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(
            address, bytes - 1, height - 1, pitch - 1, coord));
  }
#else
  return Result{};
#endif
}

static inline auto load_indices(
    const uint64_t* base,
    int channels,
    int pixels,
    int pixel,
    int channel,
    int parity) {
  return load_block<8, true>(
      base,
      pixels * 16,
      channels / 2,
      pixels * 16,
      (pixel + parity * pixels) * 2,
      channel / 2);
}

template <int Rows>
static inline void store_gradient(
    uint32_t* base,
    int channels,
    int rows,
    int pair,
    int row,
    memory::aligned_vector<uint32_t, Rows> values) {
#ifdef __SYCL_DEVICE_ONLY__
  const auto address = reinterpret_cast<intptr_t>(base);
  const BlockCoord coord{pair, row};
  if constexpr (Rows == 4) {
    __builtin_IB_subgroup_block_write_flat_u32_m4k16v1(
        address,
        channels * 2 - 1,
        rows - 1,
        channels * 4 - 1,
        coord,
        sycl::bit_cast<BlockU32x4>(values));
  } else {
    static_assert(Rows == 8);
    __builtin_IB_subgroup_block_write_flat_u32_m8k16v1(
        address,
        channels * 2 - 1,
        rows - 1,
        channels * 4 - 1,
        coord,
        sycl::bit_cast<BlockU32x8>(values));
  }
#endif
}

static constexpr bool block_surface(
    int64_t bytes,
    int64_t rows,
    int64_t pitch) {
  constexpr int64_t limit = 1 << 24;
  return bytes >= 64 && bytes <= pitch && pitch <= limit && pitch % 16 == 0 &&
      rows > 0 && rows <= limit;
}

static constexpr bool gradient_surfaces(
    int64_t channels,
    int64_t width,
    int64_t pixels,
    int64_t pitch,
    int64_t batches) {
  return channels % 32 == 0 && width >= 2 &&
      block_surface(channels * 2, pixels, pitch) &&
      (batches == 1 || pixels * pitch % 64 == 0) &&
      block_surface(channels * 2, (width + 1) / 2, channels * 4);
}

static bool aligned_base(const Tensor& tensor) {
  return reinterpret_cast<uintptr_t>(tensor.const_data_ptr()) % 64 == 0;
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

struct BlockRowLoad {
  template <int Columns>
  static void load(
      const uint32_t* row,
      int channels,
      int width,
      int channel,
      int column,
      memory::aligned_vector<uint32_t, Columns>& raw) {
    raw = load_block<Columns>(
        row, channels * 2, width, channels * 2, channel / 2, column);
  }
};

template <int K, int S, int P>
static bool launch_block_forward(
    const Tensor& x,
    const Tensor& v,
    const Tensor& idx) {
  if (!has_block_image<ForwardTile<K, S, P, BlockRowLoad>, 128>(
          at::xpu::getCurrentSYCLQueue()))
    return false;
  forward_tile_launch<K, S, P, BlockRowLoad>(x, v, idx);
  return true;
}

inline bool try_block_forward(
    const Tensor& x,
    const Tensor& v,
    const Tensor& idx,
    int kernel,
    int stride,
    int padding) {
  const int64_t channels = x.size(1), width = x.size(3);
  if (!at::xpu::getDeviceProperties(x.get_device())->has_subgroup_2d_block_io ||
      !aligned_base(x) || channels % 32 ||
      !block_surface(channels * 2, width, channels * 2))
    return false;
  if (stride == 1)
    return launch_block_forward<3, 1, 1>(x, v, idx);
  if (kernel == 2)
    return launch_block_forward<2, 2, 0>(x, v, idx);
  if (padding == 0)
    return launch_block_forward<3, 2, 0>(x, v, idx);
  return launch_block_forward<3, 2, 1>(x, v, idx);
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
    const int r = dx.div(q), px = (q - r * XT) * 4;
    const int n = dy.div(r), ph = r - n * OH, HW = OH * OW,
              pbase = ph * OW + px;
    uint32_t indices[4][2];
#pragma unroll
    for (int parity = 0; parity < 2; ++parity) {
      auto raw =
          load_indices(idx + int64_t(n) * C * HW, C, HW, pbase, cb, parity);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        indices[j][parity] = raw[2 * j + 1] == 0 ? raw[2 * j] : UINT_MAX;
    }
    auto values = load_block<4>(
        go + int64_t(n) * HW * (CS / 2), C * 2, HW, CS * 2, cb / 2, pbase);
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
            cb / 2,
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
  c10::xpu::getCurrentXPUStream()
      .queue()
      .parallel_for<BackwardNonoverlap<scalar_t>>(
          sycl::nd_range<1>(int64_t(count) * 16, 16),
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
                C,
                HW,
                pbase + block * 4,
                cb,
                parity);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int column = pw + halo + block * 4 + j;
              indices[halo + block * 4 + j][parity] = column >= 0 &&
                      column < OW && raw[j * 2 + 1] == 0 && raw[j * 2] < 65535
                  ? uint16_t(raw[j * 2])
                  : uint16_t(65535);
            }
          }
        }
        auto loaded_values = load_block<8>(
            go + int64_t(n) * HW * (CS / 2), C * 2, HW, CS * 2, cb / 2, pbase);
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
              const int channel_pair =
                  cb / 2 + it.get_sub_group().get_local_linear_id();
              base[(px + pp) * C + channel_pair] = sycl::bit_cast<uint32_t>(v);
            }
          }
          store_gradient(
              base,
              C,
              sycl::min((W + 1 - w) / 2, px + tiles),
              cb / 2,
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
  auto& queue = at::xpu::getCurrentSYCLQueue();
  if (!has_block_image<Kernel, 16>(queue))
    return false;
  queue.parallel_for<Kernel>(
      sycl::nd_range<3>(
          sycl::range<3>(x.size(0), YT, int64_t(CT) * XT * 16),
          sycl::range<3>(1, 1, 16)),
      BackwardTile<scalar_t, K, P, WholeRow>{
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
    if (cb + 32 > C || p0 + 4 > HW) {
      const int channel = cb + int(it.get_local_linear_id() % 16) * 2;
      if (channel < C) {
#pragma unroll
        for (int pixel = p0; pixel < sycl::min(p0 + 4, HW); ++pixel) {
          memory::aligned_vector<uint8_t, 2> codes;
#pragma unroll
          for (int lane = 0; lane < 2; ++lane) {
            const auto index =
                src[(int64_t(n) * C + channel + lane) * HW + pixel];
            codes[lane] = encode(index, pixel);
          }
          dst[(n * HW + pixel) * (CP / 2) + channel / 2] =
              sycl::bit_cast<uint16_t>(codes);
        }
      }
      return;
    }
    memory::aligned_vector<uint8_t, 2> codes[4];
#pragma unroll
    for (int parity = 0; parity < 2; ++parity) {
      auto raw = load_indices(src + int64_t(n) * C * HW, C, HW, p0, cb, parity);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const auto index = uint64_t(raw[j * 2 + 1]) << 32 | raw[j * 2];
        codes[j][parity] = encode(index, p0 + j);
      }
    }
#ifdef __SYCL_DEVICE_ONLY__
    BlockU16x4 packed;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      packed[j] = sycl::bit_cast<uint16_t>(codes[j]);
    __builtin_IB_subgroup_block_write_flat_u16_m4k16v1(
        reinterpret_cast<intptr_t>(dst + n * HW * (CP / 2)),
        CP - 1,
        HW - 1,
        CP - 1,
        BlockCoord{cb / 2, p0},
        packed);
#endif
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
  if (C % 8 || v.stride(3) % 8 || 2 * W + 2 >= 255 || x.sizes() != v.sizes())
    return false;
  const int CP = (C + 63) / 64 * 64;
  auto& q = at::xpu::getCurrentSYCLQueue();
  if (!block_surface(HW * 16, C / 2, HW * 16) || !block_surface(CP, HW, CP) ||
      x.size(0) * HW > INT_MAX / CP || !has_block_image<CompactIndex, 128>(q) ||
      !has_block_image<CompactBackward<scalar_t>, 256>(q))
    return false;
  const int count = x.size(0) * ((HW + 3) / 4) * ((C + 31) / 32);
  auto tmp = at::empty({x.size(0) * HW * CP}, v.options().dtype(at::kByte));
  if (!aligned_base(tmp))
    return false;
  q.parallel_for<CompactIndex>(
      sycl::nd_range<1>((int64_t(count) + 7) / 8 * 128, 128),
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
  q.parallel_for<CompactBackward<scalar_t>>(
      sycl::nd_range<1>((int64_t(total) + 255) / 256 * 256, 256),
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
  const auto pixels = v.size(2) * v.size(3), pitch = v.stride(3) * 2;
  if (stride == 1)
    return kernel == 3 && padding == 1 &&
        compact_backward_launch<scalar_t>(x, v, idx, out);
  if (!gradient_surfaces(channels, width, pixels, pitch, x.size(0)))
    return false;
  if (!block_surface(pixels * 16, channels / 2, pixels * 16))
    return false;
  using Row = BackwardTile<scalar_t, 3, 0, true>;
  if (kernel == 3 && padding == 0 && v.size(3) <= Row::columns &&
      width <= Row::tiles * 2)
    return backward_tile_impl<scalar_t, 3, 0, true>(x, v, idx, out);
  if (kernel == 2) {
    if (height % 2 == 0 && width % 2 == 0 &&
        has_block_image<BackwardNonoverlap<scalar_t>, 16>(
            at::xpu::getCurrentSYCLQueue())) {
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
  if (!at::xpu::getDeviceProperties(x.get_device())->has_subgroup_2d_block_io ||
      !aligned_base(idx) || !aligned_base(v) || !aligned_base(out))
    return false;
  if (x.scalar_type() == kHalf)
    return launch_block_backward<sycl::half>(
        x, v, idx, out, kernel, stride, padding);
  return launch_block_backward<c10::BFloat16>(
      x, v, idx, out, kernel, stride, padding);
}

} // namespace at::native::xpu::max_pool_optimized
