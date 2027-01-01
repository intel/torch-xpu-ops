/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Portions of this file are derived from PyTorch
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Kernel for fast unfold+copy
 * (borrowed from Caffe:
 * https://github.com/BVLC/caffe/blob/master/src/caffe/layers/conv_layer.cu)
 */

#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/AccumulateType.h>
#include <ATen/Dispatch.h>

#include <ATen/native/im2col_shape_check.h>
#include <ATen/native/xpu/sycl/IntegerDivider.h>
#include <ATen/xpu/XPUContext.h>
#include <comm/SYCLContext.h>
#include <comm/SYCLHelpers.h>

#include <ATen/native/xpu/sycl/Col2ImKernel.h>
#include <ATen/native/xpu/sycl/MemoryAccessUtils.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <numeric>
#include <type_traits>

namespace at::native::xpu {

namespace {

bool can_use_32bit_index(
    int64_t total_threads,
    int64_t in_numel,
    int64_t channels,
    int64_t height,
    int64_t width,
    int64_t output_height,
    int64_t output_width,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t stride_h,
    int64_t stride_w,
    int64_t dilation_h,
    int64_t dilation_w) {
  // col2im_shape_check guarantees positive height/width/output_height/
  // output_width/kernel/stride/dilation and non-negative padding.
  // IntDivider<uint32_t> requires dividends <= INT32_MAX and divisors in
  // [1, INT32_MAX] (the device-side (mul_hi(m1, n) + n) >> shift wraps in
  // 32 bits for n > INT32_MAX, and divisor > INT32_MAX makes shift == 32).
  constexpr int64_t kMaxInt32 = std::numeric_limits<int32_t>::max();
  if (channels <= 0 || total_threads > kMaxInt32 || in_numel > kMaxInt32 ||
      output_height > kMaxInt32 || output_width > kMaxInt32 ||
      kernel_h > kMaxInt32 || kernel_w > kMaxInt32 || stride_h > kMaxInt32 ||
      stride_w > kMaxInt32 || dilation_h > kMaxInt32 ||
      dilation_w > kMaxInt32) {
    return false;
  }
  if (height > kMaxInt32 - pad_h || width > kMaxInt32 - pad_w) {
    return false;
  }
  if (kernel_h - 1 > (kMaxInt32 - 1) / dilation_h ||
      kernel_w - 1 > (kMaxInt32 - 1) / dilation_w) {
    return false;
  }
  if (channels > kMaxInt32 / kernel_h) {
    return false;
  }
  return true;
}

} // namespace

template <typename T, typename IndexT, bool IsPermuted>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void col2im_ff_kernel(
    const T* in_data,
    const IndexT total_threads,
    const IndexT image_size,
    const IndexT output_height,
    const IndexT output_width,
    const IndexT kernel_h,
    const IndexT kernel_w,
    const IndexT n_input_plane,
    const IndexT pad_h,
    const IndexT pad_w,
    const IndexT stride_h,
    const IndexT stride_w,
    const IndexT kernel_extent_h,
    const IndexT kernel_extent_w,
    const at::detail::IntDivider<IndexT> div_width,
    const at::detail::IntDivider<IndexT> div_height,
    const at::detail::IntDivider<IndexT> div_channels,
    const at::detail::IntDivider<IndexT> div_stride_h,
    const at::detail::IntDivider<IndexT> div_stride_w,
    const at::detail::IntDivider<IndexT> div_dilation_h,
    const at::detail::IntDivider<IndexT> div_dilation_w,
    const IndexT col_batch_stride,
    const int64_t im_batch_stride,
    T* out_data) {
  auto itemId = syclext::this_work_item::get_nd_item<1>();
  const size_t gid = itemId.get_global_id(0);
  if (gid >= static_cast<size_t>(total_threads)) {
    return;
  }

  const IndexT id = static_cast<IndexT>(gid);
  const auto w_dm = div_width.divmod(id);
  const auto h_dm = div_height.divmod(w_dm.div);
  const auto c_dm = div_channels.divmod(h_dm.div);
  const IndexT w_im = w_dm.mod + pad_w;
  const IndexT h_im = h_dm.mod + pad_h;
  const IndexT c_im = c_dm.mod;
  const IndexT batch_idx = c_dm.div;

  const IndexT w_col_start = (w_im < kernel_extent_w)
      ? IndexT(0)
      : div_stride_w.div(w_im - kernel_extent_w) + IndexT(1);
  const IndexT w_col_end =
      std::min<IndexT>(div_stride_w.div(w_im) + IndexT(1), output_width);
  const IndexT h_col_start = (h_im < kernel_extent_h)
      ? IndexT(0)
      : div_stride_h.div(h_im - kernel_extent_h) + IndexT(1);
  const IndexT h_col_end =
      std::min<IndexT>(div_stride_h.div(h_im) + IndexT(1), output_height);

  using acc_t = at::acc_type_device<T, at::kXPU>;
  acc_t val = static_cast<acc_t>(0);

  const T* batch_in =
      in_data + static_cast<size_t>(batch_idx) * col_batch_stride;
  const IndexT c_base = c_im * kernel_h;
  for (IndexT h_col = h_col_start; h_col < h_col_end; ++h_col) {
    const auto hk_dm = div_dilation_h.divmod(h_im - h_col * stride_h);
    if (hk_dm.mod != IndexT(0)) {
      continue;
    }
    const IndexT h_base = (c_base + hk_dm.div) * kernel_w;
    for (IndexT w_col = w_col_start; w_col < w_col_end; ++w_col) {
      const auto wk_dm = div_dilation_w.divmod(w_im - w_col * stride_w);
      if (wk_dm.mod == IndexT(0)) {
        const IndexT data_col_index = [&]() {
          if constexpr (IsPermuted) {
            return (h_col * output_width + w_col) * n_input_plane +
                (h_base + wk_dm.div);
          } else {
            return ((h_base + wk_dm.div) * output_height + h_col) *
                output_width +
                w_col;
          }
        }();
        val += static_cast<acc_t>(batch_in[data_col_index]);
      }
    }
  }
  const size_t inner =
      static_cast<size_t>(id) - static_cast<size_t>(batch_idx) * image_size;
  out_data[static_cast<size_t>(batch_idx) * im_batch_stride + inner] =
      static_cast<T>(val);
}

template <typename T, typename IndexT, bool IsPermuted>
static void col2im_kernel_impl(
    const T* data_col,
    const int64_t batch_size,
    const int64_t channels,
    const int64_t height,
    const int64_t width,
    const int64_t output_height,
    const int64_t output_width,
    const int64_t kernel_h,
    const int64_t kernel_w,
    const int64_t pad_h,
    const int64_t pad_w,
    const int64_t stride_h,
    const int64_t stride_w,
    const int64_t dilation_h,
    const int64_t dilation_w,
    const int64_t col_batch_stride,
    const int64_t im_batch_stride,
    T* data_im) {
  const int64_t image_size = channels * width * height;
  const int64_t total_threads = batch_size * image_size;
  if (total_threads == 0) {
    return;
  }

  const int64_t n_input_plane = channels * kernel_h * kernel_w;
  const int64_t kernel_extent_h = (kernel_h - 1) * dilation_h + 1;
  const int64_t kernel_extent_w = (kernel_w - 1) * dilation_w + 1;

  int64_t local_range = at::xpu::getKernelMaxWorkGroupSize<
      col2im_ff_kernel<T, IndexT, IsPermuted>>();
  int64_t global_range =
      ((total_threads + local_range - 1) / local_range) * local_range;

  sycl_kernel_submit<col2im_ff_kernel<T, IndexT, IsPermuted>>(
      ::sycl::range<1>(global_range),
      ::sycl::range<1>(local_range),
      at::xpu::getCurrentXPUStream(),
      0,
      data_col,
      static_cast<IndexT>(total_threads),
      static_cast<IndexT>(image_size),
      static_cast<IndexT>(output_height),
      static_cast<IndexT>(output_width),
      static_cast<IndexT>(kernel_h),
      static_cast<IndexT>(kernel_w),
      static_cast<IndexT>(n_input_plane),
      static_cast<IndexT>(pad_h),
      static_cast<IndexT>(pad_w),
      static_cast<IndexT>(stride_h),
      static_cast<IndexT>(stride_w),
      static_cast<IndexT>(kernel_extent_h),
      static_cast<IndexT>(kernel_extent_w),
      at::detail::IntDivider<IndexT>(static_cast<IndexT>(width)),
      at::detail::IntDivider<IndexT>(static_cast<IndexT>(height)),
      at::detail::IntDivider<IndexT>(static_cast<IndexT>(channels)),
      at::detail::IntDivider<IndexT>(static_cast<IndexT>(stride_h)),
      at::detail::IntDivider<IndexT>(static_cast<IndexT>(stride_w)),
      at::detail::IntDivider<IndexT>(static_cast<IndexT>(dilation_h)),
      at::detail::IntDivider<IndexT>(static_cast<IndexT>(dilation_w)),
      static_cast<IndexT>(col_batch_stride),
      im_batch_stride,
      data_im);
}

template <typename T>
static void col2im_kernel(
    const T* data_col,
    const int64_t batch_size,
    const int64_t channels,
    const int64_t height,
    const int64_t width,
    const int64_t output_height,
    const int64_t output_width,
    const int64_t kernel_h,
    const int64_t kernel_w,
    const int64_t pad_h,
    const int64_t pad_w,
    const int64_t stride_h,
    const int64_t stride_w,
    const int64_t dilation_h,
    const int64_t dilation_w,
    const int64_t col_batch_stride,
    const int64_t im_batch_stride,
    const bool is_permuted,
    T* data_im) {
  const int64_t total_threads = batch_size * channels * width * height;
  const int64_t in_numel = batch_size * col_batch_stride;
  const bool use_32bit = can_use_32bit_index(
      total_threads,
      in_numel,
      channels,
      height,
      width,
      output_height,
      output_width,
      kernel_h,
      kernel_w,
      pad_h,
      pad_w,
      stride_h,
      stride_w,
      dilation_h,
      dilation_w);
  auto dispatch = [&](auto index_tag, auto perm_tag) {
    using IndexT = decltype(index_tag);
    constexpr bool IsPermuted = decltype(perm_tag)::value;
    col2im_kernel_impl<T, IndexT, IsPermuted>(
        data_col,
        batch_size,
        channels,
        height,
        width,
        output_height,
        output_width,
        kernel_h,
        kernel_w,
        pad_h,
        pad_w,
        stride_h,
        stride_w,
        dilation_h,
        dilation_w,
        col_batch_stride,
        im_batch_stride,
        data_im);
  };
  if (use_32bit) {
    if (is_permuted) {
      dispatch(uint32_t{}, std::true_type{});
    } else {
      dispatch(uint32_t{}, std::false_type{});
    }
  } else {
    if (is_permuted) {
      dispatch(int64_t{}, std::true_type{});
    } else {
      dispatch(int64_t{}, std::false_type{});
    }
  }
}

namespace col2im_detail {

using Vec16B = memory::aligned_vector<uint32_t, 4>;
using U32Divider = at::detail::IntDivider<uint32_t>;
constexpr int kSubgroupSize = 32;
constexpr int kVecBytes = 16;
constexpr int kVecShift = 4;
constexpr uint32_t kVecAlignMask = kVecBytes - 1;
constexpr int kCacheLineBytes = 64;
// Cap work-group size at 8 sub-groups of 32 (256 work-items) so per-WG
// register/SLM footprints match target_slm = dev_slm / xve_threads_per_xve
// and preserve multi-WG Xe-core occupancy on devices with > 8 XVEs/Xe-core.
constexpr int kMaxWorkGroupSize = 256;
// Target halo_factor = 1.25 => row_tile >= (kernel_h - 1) / 0.25 = 4*(kh - 1).
constexpr int kHaloRowMultiple = 4;
// Minimum per-channel-tile staging width (bytes) for coalesced 16B loads.
constexpr int kMinChTileBytes = 256;
constexpr uint32_t kInvalidOffset = 1u << 28;
constexpr int kLoadUnroll = 4;

struct Col2ImTileParams {
  const char* in_ptr;
  char* out_ptr;
  int channels, out_height, out_width, col_height, col_width;
  int kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w;
  int num_blocks, kernel_area, col_channels, is_channel_last;
  int channels_per_tile, rows_per_tile, num_channel_tiles, num_row_tiles;
  int wg_size, slm_tile_vecs, slot_vecs, slm_row_vecs, global_row_vecs;
  int full_ch_vecs, tail_ch_vecs, full_out_vecs, tail_out_vecs, out_vecs_per_ch;
  int slm_kh_stride, slm_kw_stride, slm_oh_stride, slm_ow_stride, slm_ch_stride;
  U32Divider div_out_width, div_stride_h, div_stride_w;
  U32Divider div_full_out_vecs, div_tail_out_vecs, div_slot_vecs;
  U32Divider div_kernel_area, div_kernel_w, div_full_ch_vecs, div_tail_ch_vecs;
};

inline int64_t ceil_div(int64_t a, int64_t b) {
  return (a + b - 1) / b;
}

inline int64_t compute_tile_slm_bytes(
    int64_t slm_tile_vecs,
    int64_t out_width,
    int64_t rows_per_tile,
    int64_t max_cover_h,
    int64_t max_cover_w) {
  if (max_cover_h <= 0 || max_cover_w <= 0) {
    return slm_tile_vecs * static_cast<int64_t>(sizeof(Vec16B));
  }
  return (slm_tile_vecs + 1) * static_cast<int64_t>(sizeof(Vec16B)) +
      (out_width * max_cover_w + rows_per_tile * max_cover_h) *
      static_cast<int64_t>(sizeof(int));
}

template <int kMaxCoverH, int kMaxCoverW>
inline void build_axis_offset_tables(
    const Col2ImTileParams& p,
    uint32_t local_id,
    uint32_t row_start,
    uint32_t valid_rows,
    uint32_t col_h_base,
    int* RESTRICT slm_table) {
  const uint32_t wg_size = static_cast<uint32_t>(p.wg_size);
  const uint32_t out_w = static_cast<uint32_t>(p.out_width);
  for (uint32_t e = local_id; e < out_w * kMaxCoverW; e += wg_size) {
    const uint32_t c = e / kMaxCoverW, wc = e - c * kMaxCoverW;
    const auto dm = p.div_stride_w.divmod(c + p.pad_w);
    const int cw = static_cast<int>(dm.div) - static_cast<int>(wc);
    const uint32_t kw = dm.mod + wc * p.stride_w;
    slm_table[e] =
        (static_cast<uint32_t>(cw) < static_cast<uint32_t>(p.col_width) &&
         kw < static_cast<uint32_t>(p.kernel_w))
        ? static_cast<int>(kw * p.slm_kw_stride + cw * p.slm_ow_stride)
        : static_cast<int>(kInvalidOffset);
  }
  for (uint32_t e = local_id; e < valid_rows * kMaxCoverH; e += wg_size) {
    const uint32_t r = e / kMaxCoverH, hc = e - r * kMaxCoverH;
    const auto dm = p.div_stride_h.divmod(row_start + r + p.pad_h);
    const int ch = static_cast<int>(dm.div) - static_cast<int>(hc);
    const uint32_t kh = dm.mod + hc * p.stride_h;
    slm_table[out_w * kMaxCoverW + e] =
        (static_cast<uint32_t>(ch) < static_cast<uint32_t>(p.col_height) &&
         kh < static_cast<uint32_t>(p.kernel_h))
        ? static_cast<int>(
              kh * p.slm_kh_stride + (ch - col_h_base) * p.slm_oh_stride)
        : static_cast<int>(kInvalidOffset);
  }
}

inline int input_rows_for_slice(
    int row_lo,
    int row_hi,
    int kernel_h,
    int stride_h,
    int pad_h,
    int col_height) {
  const int min_num = row_lo + pad_h - (kernel_h - 1);
  const int lo =
      min_num <= 0 ? 0 : static_cast<int>(ceil_div(min_num, stride_h));
  const int hi = std::min(col_height - 1, (row_hi - 1 + pad_h) / stride_h);
  return std::max(0, hi - lo + 1);
}

inline int compute_cf_slot_vecs(
    int64_t rows_per_tile,
    int64_t stride_h,
    int64_t col_width,
    int64_t elem_bytes) {
  const int64_t slice_bytes =
      ceil_div(rows_per_tile, stride_h) * col_width * elem_bytes;
  return static_cast<int>(
      std::max<int64_t>(1, (slice_bytes + 2 * kVecBytes - 2) / kVecBytes + 1));
}

inline uint32_t cf_col_h_lo(
    uint32_t row_start,
    int pad_h,
    uint32_t kh,
    int stride_h,
    const U32Divider& div_stride_h) {
  const int lo = static_cast<int>(row_start) + pad_h - static_cast<int>(kh);
  return lo > 0 ? div_stride_h.div(static_cast<uint32_t>(lo + stride_h - 1))
                : 0u;
}

} // namespace col2im_detail

template <typename T, int kMaxCoverH, int kMaxCoverW>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (syclexp::sub_group_size<col2im_detail::kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void col2im_tiled_kernel_impl(col2im_detail::Col2ImTileParams p) {
  constexpr int kElemBytes = sizeof(T);
  constexpr int kVecElems = col2im_detail::kVecBytes / kElemBytes;
  using Vec16B = col2im_detail::Vec16B;
  using OutVec = memory::aligned_vector<T, kVecElems>;
  using acc_t = at::acc_type_device<T, at::kXPU>;

  auto item = syclext::this_work_item::get_nd_item<1>();
  const uint32_t local_id = static_cast<uint32_t>(item.get_local_id(0));
  const uint32_t group_id = static_cast<uint32_t>(item.get_group(0));
  const uint32_t wg_size = static_cast<uint32_t>(p.wg_size);
  const uint32_t ch_tile_idx = group_id % p.num_channel_tiles;
  const uint32_t rem = group_id / p.num_channel_tiles;
  const uint32_t row_tile_idx = rem % p.num_row_tiles;
  const uint32_t batch_idx = rem / p.num_row_tiles;
  const uint32_t ch_start = ch_tile_idx * p.channels_per_tile;
  const uint32_t valid_ch = std::min<uint32_t>(
      p.channels_per_tile, static_cast<uint32_t>(p.channels) - ch_start);
  const uint32_t row_start = row_tile_idx * p.rows_per_tile;
  const uint32_t valid_rows = std::min<uint32_t>(
      p.rows_per_tile, static_cast<uint32_t>(p.out_height) - row_start);
  const bool is_last_row =
      row_tile_idx + 1u == static_cast<uint32_t>(p.num_row_tiles);
  const bool is_last_ch =
      ch_tile_idx + 1u == static_cast<uint32_t>(p.num_channel_tiles);
  const uint32_t out_vecs_per_ch =
      static_cast<uint32_t>(is_last_row ? p.tail_out_vecs : p.full_out_vecs);
  const auto div_out_vecs =
      is_last_row ? p.div_tail_out_vecs : p.div_full_out_vecs;
  const bool h_tiled = !p.is_channel_last && p.rows_per_tile < p.out_height;

  auto* slm_raw =
      static_cast<Vec16B*>(syclexp::get_work_group_scratch_memory());
  auto* RESTRICT slm_tile = sycl::address_space_cast<
                                sycl::access::address_space::local_space,
                                sycl::access::decorated::no>(slm_raw)
                                .get();

  uint32_t slm_base_elem = 0;
  uint32_t col_h_base = 0;
  if (p.is_channel_last) {
    // Channel-last [N, L, CK]: stage covering col_h rows for this channel tile.
    const int min_num =
        static_cast<int>(row_start) + p.pad_h - (p.kernel_h - 1);
    const uint32_t col_h_lo = min_num > 0
        ? p.div_stride_h.div(static_cast<uint32_t>(min_num + p.stride_h - 1))
        : 0u;
    const uint32_t col_h_hi = std::min<uint32_t>(
        p.col_height - 1,
        p.div_stride_h.div(row_start + valid_rows - 1 + p.pad_h));
    const uint32_t num_rows = col_h_hi >= col_h_lo
        ? (col_h_hi - col_h_lo + 1u) * static_cast<uint32_t>(p.col_width)
        : 0u;
    col_h_base = col_h_lo;
    const uint32_t first_blk = col_h_lo * static_cast<uint32_t>(p.col_width);
    const uint32_t ch_vecs =
        static_cast<uint32_t>(is_last_ch ? p.tail_ch_vecs : p.full_ch_vecs);
    const auto div_ch_vecs =
        is_last_ch ? p.div_tail_ch_vecs : p.div_full_ch_vecs;
    const uint32_t total_vecs = num_rows * ch_vecs;
    const Vec16B* RESTRICT src = reinterpret_cast<const Vec16B*>(p.in_ptr);
    const size_t ch_vec_start =
        (static_cast<size_t>(ch_start) * p.kernel_area * kElemBytes) >>
        col2im_detail::kVecShift;
    for (uint32_t base = local_id; base < total_vecs;
         base += wg_size * col2im_detail::kLoadUnroll) {
      std::array<Vec16B, col2im_detail::kLoadUnroll> tmp{};
#pragma unroll
      for (int u = 0; u < col2im_detail::kLoadUnroll; ++u) {
        if (const uint32_t idx = base + u * wg_size; idx < total_vecs) {
          const auto dm = div_ch_vecs.divmod(idx);
          const size_t grow = static_cast<size_t>(batch_idx) * p.num_blocks +
              first_blk + dm.div;
          tmp[u] = src[grow * p.global_row_vecs + ch_vec_start + dm.mod];
        }
      }
#pragma unroll
      for (int u = 0; u < col2im_detail::kLoadUnroll; ++u) {
        if (const uint32_t idx = base + u * wg_size; idx < total_vecs) {
          const auto dm = div_ch_vecs.divmod(idx);
          slm_tile[dm.div * p.slm_row_vecs + dm.mod] = tmp[u];
        }
      }
    }
  } else if (!h_tiled) {
    // Full-height channel-first: single bulk 4x-unrolled 16B load.
    const size_t byte_off = (static_cast<size_t>(batch_idx) * p.col_channels +
                             static_cast<size_t>(ch_start) * p.kernel_area) *
        static_cast<size_t>(p.num_blocks) * kElemBytes;
    const uint32_t misalign =
        (reinterpret_cast<uintptr_t>(p.in_ptr) + byte_off) &
        col2im_detail::kVecAlignMask;
    const Vec16B* RESTRICT src =
        reinterpret_cast<const Vec16B*>(p.in_ptr + (byte_off - misalign));
    slm_base_elem = misalign / kElemBytes;
    const uint32_t total_vecs =
        (misalign + valid_ch * p.kernel_area * p.num_blocks * kElemBytes +
         col2im_detail::kVecAlignMask) >>
        col2im_detail::kVecShift;
    for (uint32_t base = local_id; base < total_vecs;
         base += wg_size * col2im_detail::kLoadUnroll) {
      std::array<Vec16B, col2im_detail::kLoadUnroll> tmp{};
#pragma unroll
      for (int u = 0; u < col2im_detail::kLoadUnroll; ++u) {
        if (const uint32_t idx = base + u * wg_size; idx < total_vecs) {
          tmp[u] = src[idx];
        }
      }
#pragma unroll
      for (int u = 0; u < col2im_detail::kLoadUnroll; ++u) {
        if (const uint32_t idx = base + u * wg_size; idx < total_vecs) {
          slm_tile[idx] = tmp[u];
        }
      }
    }
  } else {
    // H-tiled channel-first: load only the contiguous col_h range per
    // (c_local, kh, kw) mapping into [row_start, row_start + valid_rows).
    const Vec16B* RESTRICT src = reinterpret_cast<const Vec16B*>(p.in_ptr);
    const uint32_t total_vecs =
        valid_ch * static_cast<uint32_t>(p.kernel_area * p.slot_vecs);
    for (uint32_t idx = local_id; idx < total_vecs; idx += wg_size) {
      const auto s_dm = p.div_slot_vecs.divmod(idx);
      const uint32_t slice = s_dm.div;
      const uint32_t kh = p.div_kernel_w.div(p.div_kernel_area.mod(slice));
      const uint32_t lo = col2im_detail::cf_col_h_lo(
          row_start, p.pad_h, kh, p.stride_h, p.div_stride_h);
      const int hi_num = static_cast<int>(row_start + valid_rows - 1) +
          p.pad_h - static_cast<int>(kh);
      if (hi_num < 0) {
        continue;
      }
      const uint32_t hi = std::min<uint32_t>(
          p.col_height - 1, p.div_stride_h.div(static_cast<uint32_t>(hi_num)));
      if (hi < lo) {
        continue;
      }
      const size_t elem_off =
          (static_cast<size_t>(batch_idx) * p.col_channels +
           static_cast<size_t>(ch_start) * p.kernel_area + slice) *
              p.num_blocks +
          static_cast<size_t>(lo) * p.col_width;
      const uint32_t mis = static_cast<uint32_t>(elem_off & (kVecElems - 1));
      const uint32_t slice_vecs =
          (mis + (hi - lo + 1u) * p.col_width + kVecElems - 1u) / kVecElems;
      if (s_dm.mod < slice_vecs) {
        slm_tile[idx] = src[(elem_off / kVecElems) + s_dm.mod];
      }
    }
  }
  int* RESTRICT slm_table =
      reinterpret_cast<int*>(slm_tile + (p.slm_tile_vecs + 1));
  if constexpr (kMaxCoverH > 0 && kMaxCoverW > 0) {
    if (local_id == 0) {
      Vec16B zero_vec;
      zero_vec[0] = zero_vec[1] = zero_vec[2] = zero_vec[3] = 0u;
      slm_tile[p.slm_tile_vecs] = zero_vec;
    }
    col2im_detail::build_axis_offset_tables<kMaxCoverH, kMaxCoverW>(
        p, local_id, row_start, valid_rows, col_h_base, slm_table);
  }
  sycl::group_barrier(item.get_group());

  const T* RESTRICT slm_elems = reinterpret_cast<const T*>(slm_tile);
  OutVec* RESTRICT out_vecs = reinterpret_cast<OutVec*>(p.out_ptr);
  const uint32_t total_out_vecs = valid_ch * out_vecs_per_ch;
  const uint32_t out_w = static_cast<uint32_t>(p.out_width);
  const uint32_t row_start_vec = (row_start * out_w) / kVecElems;
  const uint32_t slot_elems = static_cast<uint32_t>(p.slot_vecs) * kVecElems;
  const uint32_t zero_slot_elem =
      static_cast<uint32_t>(p.slm_tile_vecs) * kVecElems;

  for (uint32_t vec_idx = local_id; vec_idx < total_out_vecs;
       vec_idx += wg_size) {
    const auto ch_dm = div_out_vecs.divmod(vec_idx);
    const uint32_t ch_local = ch_dm.div;
    const uint32_t ch_vec = ch_dm.mod;
    const auto px_dm = p.div_out_width.divmod(ch_vec * kVecElems);
    uint32_t row_rel = px_dm.div;
    uint32_t col_idx = px_dm.mod;
    const uint32_t ch_slm_base =
        slm_base_elem + ch_local * static_cast<uint32_t>(p.slm_ch_stride);

    OutVec out_vec;
#pragma unroll
    for (int j = 0; j < kVecElems; ++j) {
      acc_t acc = static_cast<acc_t>(0);
      if constexpr (kMaxCoverH > 0 && kMaxCoverW > 0) {
        std::array<uint32_t, kMaxCoverH> row_offs{};
        std::array<uint32_t, kMaxCoverW> col_offs{};
#pragma unroll
        for (int ch = 0; ch < kMaxCoverH; ++ch) {
          row_offs[ch] =
              static_cast<uint32_t>(
                  slm_table[out_w * kMaxCoverW + row_rel * kMaxCoverH + ch]) +
              ch_slm_base;
        }
#pragma unroll
        for (int cw = 0; cw < kMaxCoverW; ++cw) {
          col_offs[cw] =
              static_cast<uint32_t>(slm_table[col_idx * kMaxCoverW + cw]);
        }
#pragma unroll
        for (int ch = kMaxCoverH - 1; ch >= 0; --ch) {
#pragma unroll
          for (int cw = kMaxCoverW - 1; cw >= 0; --cw) {
            const uint32_t idx =
                std::min(row_offs[ch] + col_offs[cw], zero_slot_elem);
            acc += static_cast<acc_t>(slm_elems[idx]);
          }
        }
      } else {
        const uint32_t h_im = row_start + row_rel + p.pad_h;
        const uint32_t w_im = col_idx + p.pad_w;
        const uint32_t h_lo = h_im < static_cast<uint32_t>(p.kernel_h)
            ? 0u
            : p.div_stride_h.div(h_im - p.kernel_h) + 1u;
        const uint32_t h_hi =
            std::min<uint32_t>(p.div_stride_h.div(h_im) + 1u, p.col_height);
        const uint32_t w_lo = w_im < static_cast<uint32_t>(p.kernel_w)
            ? 0u
            : p.div_stride_w.div(w_im - p.kernel_w) + 1u;
        const uint32_t w_hi =
            std::min<uint32_t>(p.div_stride_w.div(w_im) + 1u, p.col_width);
        for (uint32_t ch_h = h_lo; ch_h < h_hi; ++ch_h) {
          const uint32_t kh = h_im - ch_h * p.stride_h;
          const uint32_t lo_h = h_tiled
              ? col2im_detail::cf_col_h_lo(
                    row_start, p.pad_h, kh, p.stride_h, p.div_stride_h)
              : 0u;
          const uint32_t row_off = ch_slm_base + kh * p.slm_kh_stride +
              (ch_h - col_h_base) * p.slm_oh_stride;
          for (uint32_t ch_w = w_lo; ch_w < w_hi; ++ch_w) {
            const uint32_t kw = w_im - ch_w * p.stride_w;
            uint32_t slm_idx;
            if (h_tiled) {
              const uint32_t slice =
                  ch_local * p.kernel_area + kh * p.kernel_w + kw;
              const size_t elem_off =
                  (static_cast<size_t>(batch_idx) * p.col_channels +
                   static_cast<size_t>(ch_start) * p.kernel_area + slice) *
                      p.num_blocks +
                  static_cast<size_t>(lo_h) * p.col_width;
              slm_idx = slice * slot_elems +
                  static_cast<uint32_t>(elem_off & (kVecElems - 1)) +
                  (ch_h - lo_h) * p.col_width + ch_w;
            } else {
              slm_idx = row_off + kw * p.slm_kw_stride + ch_w * p.slm_ow_stride;
            }
            acc += static_cast<acc_t>(slm_elems[slm_idx]);
          }
        }
      }
      out_vec[j] = static_cast<T>(acc);
      if (++col_idx == out_w) {
        col_idx = 0;
        ++row_rel;
      }
    }

    const size_t out_vec_idx =
        static_cast<size_t>(batch_idx * p.channels + ch_start + ch_local) *
            p.out_vecs_per_ch +
        row_start_vec + ch_vec;
    out_vecs[out_vec_idx] = out_vec;
  }
}

namespace {

template <typename T, int kH, int kW>
bool launch_col2im_tiled(
    const col2im_detail::Col2ImTileParams& p,
    int64_t num_tasks,
    size_t slm_bytes) {
  constexpr auto kfn = col2im_tiled_kernel_impl<T, kH, kW>;
  const auto stream = at::xpu::getCurrentXPUStream();
  if (static_cast<int64_t>(at::xpu::getKernelMaxWorkGroupSize<kfn>(
          stream.device_index())) < p.wg_size) {
    return false;
  }
  sycl_kernel_submit<kfn>(
      num_tasks * p.wg_size, p.wg_size, stream, slm_bytes, p);
  return true;
}

template <typename T>
bool dispatch_col2im_tiled(
    int cover_cls,
    const col2im_detail::Col2ImTileParams& p,
    int64_t num_tasks,
    size_t slm_bytes) {
  switch (cover_cls) {
    case 0:
      return launch_col2im_tiled<T, 1, 1>(p, num_tasks, slm_bytes);
    case 1:
      return launch_col2im_tiled<T, 2, 2>(p, num_tasks, slm_bytes);
    case 2:
      return launch_col2im_tiled<T, 9, 1>(p, num_tasks, slm_bytes);
    case 3:
      return launch_col2im_tiled<T, 4, 4>(p, num_tasks, slm_bytes);
    default:
      return launch_col2im_tiled<T, 0, 0>(p, num_tasks, slm_bytes);
  }
}

bool try_col2im_fast_path(
    const Tensor& input,
    const Tensor& output,
    int64_t out_h,
    int64_t out_w,
    int64_t kh,
    int64_t kw,
    int64_t dh,
    int64_t dw,
    int64_t ph,
    int64_t pw,
    int64_t sh,
    int64_t sw,
    bool allow_tables = true) {
  TORCH_INTERNAL_ASSERT(!output.is_alias_of(input));
  const auto dtype = input.scalar_type();
  if (dh != 1 || dw != 1 || input.dim() != 3 || !output.is_contiguous() ||
      output.scalar_type() != dtype ||
      (dtype != at::kHalf && dtype != at::kBFloat16 && dtype != at::kFloat)) {
    return false;
  }
  constexpr int64_t kMaxInt = (int64_t(1) << 30) - 1;
  const int64_t batch_size = input.size(0), col_channels = input.size(1),
                num_blocks = input.size(2), kernel_area = kh * kw;
  if (batch_size <= 0 || col_channels <= 0 || num_blocks <= 0 || out_h <= 0 ||
      out_w <= 0 || out_h > kMaxInt || out_w > kMaxInt || kh > kMaxInt ||
      kw > kMaxInt || sh > kMaxInt || sw > kMaxInt || ph > kMaxInt ||
      pw > kMaxInt || out_h + 2 * ph > kMaxInt || out_w + 2 * pw > kMaxInt ||
      out_h + ph + sh > kMaxInt || out_w + pw + sw > kMaxInt ||
      kh > kMaxInt / kw || out_h > kMaxInt / out_w || batch_size > kMaxInt ||
      col_channels > kMaxInt || num_blocks > kMaxInt ||
      input.numel() >= (int64_t(1) << 31) ||
      output.numel() >= (int64_t(1) << 31)) {
    return false;
  }
  const int elem_bytes = static_cast<int>(input.element_size());
  const int vec_elems = col2im_detail::kVecBytes / elem_bytes;
  const bool is_channel_last = !input.is_contiguous();
  if ((out_h * out_w) % vec_elems != 0 ||
      ((reinterpret_cast<uintptr_t>(input.const_data_ptr()) |
        reinterpret_cast<uintptr_t>(output.data_ptr())) &
       col2im_detail::kVecAlignMask)) {
    return false;
  }
  if (!is_channel_last) {
    if (input.numel() % vec_elems != 0) {
      return false;
    }
  } else if (
      !input.transpose(1, 2).is_contiguous() ||
      (col_channels * elem_bytes) % col2im_detail::kVecBytes != 0) {
    return false;
  }
  const auto* dev_prop = at::xpu::getCurrentDeviceProperties();
  const auto& sgs = dev_prop->sub_group_sizes;
  if (std::find(sgs.begin(), sgs.end(), col2im_detail::kSubgroupSize) ==
      sgs.end()) {
    return false;
  }

  using namespace col2im_detail;
  const int64_t channels = col_channels / kernel_area;
  const int64_t col_h = (out_h + 2 * ph - kh) / sh + 1;
  const int64_t col_w = (out_w + 2 * pw - kw) / sw + 1;
  const int64_t dev_slm = at::xpu::getDeviceLocalMemSize();
  const int64_t xve_per_xc =
      std::max<int64_t>(1, at::xpu::getDeviceEUCountPerXeCore());
  const int64_t xve_threads_per_xve =
      std::max<int64_t>(1, dev_prop->gpu_hw_threads_per_eu);
  const int wg_size = (std::min<int>(
                           kMaxWorkGroupSize,
                           std::min<int>(
                               xve_per_xc * kSubgroupSize,
                               at::xpu::getDeviceMaxWorkGroupSize())) /
                       kSubgroupSize) *
      kSubgroupSize;
  if (dev_slm <= 0 || wg_size < kSubgroupSize) {
    return false;
  }
  const int64_t target_slm = dev_slm / xve_threads_per_xve;
  const int req_h = static_cast<int>((kh - 1) / sh + 1);
  const int req_w = static_cast<int>((kw - 1) / sw + 1);
  int cover_cls = -1, max_cov_h = 0, max_cov_w = 0;
  if (allow_tables) {
    if (req_h <= 1 && req_w <= 1) {
      cover_cls = 0, max_cov_h = 1, max_cov_w = 1;
    } else if (req_h <= 2 && req_w <= 2) {
      cover_cls = 1, max_cov_h = 2, max_cov_w = 2;
    } else if (req_h <= 9 && req_w <= 1) {
      cover_cls = 2, max_cov_h = 9, max_cov_w = 1;
    } else if (req_h <= 4 && req_w <= 4) {
      cover_cls = 3, max_cov_h = 4, max_cov_w = 4;
    }
  }
  auto retry_dynamic = [&]() {
    return try_col2im_fast_path(
        input, output, out_h, out_w, kh, kw, dh, dw, ph, pw, sh, sw, false);
  };

  const bool has_tables = cover_cls >= 0;
  const int64_t zero_b = has_tables ? kVecBytes : 0;
  const int64_t col_tbl_b =
      has_tables ? out_w * max_cov_w * static_cast<int64_t>(sizeof(int)) : 0;
  int row_tile = static_cast<int>(out_h);
  int ch_tile = 1;
  int slot_vecs = 1;
  int slm_vecs = 0;
  if (!is_channel_last) {
    const int64_t row_tbl_b =
        has_tables ? out_h * max_cov_h * static_cast<int64_t>(sizeof(int)) : 0;
    const int64_t avail = target_slm - zero_b - col_tbl_b - row_tbl_b;
    const int64_t unit_ch_bytes = kernel_area * num_blocks * elem_bytes;
    if (unit_ch_bytes + 2 * kVecBytes <= avail) {
      const int64_t budget = std::max<int64_t>(0, avail - 2 * kVecBytes);
      // Align multi-tile channel-first tiles to 64-byte output cache lines;
      // keep single-tile shapes (max_ch == channels) unsplit.
      const int ch_q = static_cast<int>(
          kCacheLineBytes /
          std::gcd<int64_t>(kCacheLineBytes, out_h * out_w * elem_bytes));
      const int max_ch = static_cast<int>(std::max<int64_t>(
          1, std::min<int64_t>(channels, budget / unit_ch_bytes)));
      ch_tile = (max_ch < channels && max_ch >= ch_q) ? (max_ch / ch_q) * ch_q
                                                      : max_ch;
      slm_vecs = static_cast<int>(std::max<int64_t>(
          1, (ch_tile * unit_ch_bytes + 2 * kVecBytes - 2) / kVecBytes + 1));
    } else if (has_tables) {
      // H-tiled channel-first shapes route to the dynamic <T, 0, 0> kernel.
      return retry_dynamic();
    } else {
      // Slice output along H so SLM per channel shrinks from K*L to
      // ~K * ceil(row_tile / stride_h) * col_w (zero halo).
      const int row_q =
          vec_elems / std::gcd(vec_elems, static_cast<int>(out_w));
      const int64_t row_bytes = kernel_area * col_w * elem_bytes;
      const int64_t max_in_rows = std::max<int64_t>(
          1, (target_slm / std::max<int64_t>(1, row_bytes)) - 1);
      row_tile = static_cast<int>(std::min<int64_t>(
          out_h,
          std::max<int64_t>(row_q, ((max_in_rows * sh) / row_q) * row_q)));
      if (row_tile >= out_h) {
        row_tile = static_cast<int>(out_h);
        slm_vecs = static_cast<int>(std::max<int64_t>(
            1, (unit_ch_bytes + 2 * kVecBytes - 2) / kVecBytes + 1));
      } else {
        slot_vecs = compute_cf_slot_vecs(row_tile, sh, col_w, elem_bytes);
        const int64_t ch_vecs = kernel_area * slot_vecs;
        ch_tile = static_cast<int>(std::max<int64_t>(
            1,
            std::min<int64_t>(
                channels,
                (target_slm / kVecBytes) / std::max<int64_t>(1, ch_vecs))));
        slm_vecs = static_cast<int>(ch_tile * ch_vecs);
      }
    }
  } else {
    // O(1) analytical channel-last tile sizing (no search, no cache):
    // When kernel_h > stride_h, set row_tile from target halo_factor = 1.25
    // (row_tile >= 4 * (kernel_h - 1)) and size ch_tile to fit target_slm.
    const int ch_q = static_cast<int>(
        kVecBytes / std::gcd<int64_t>(kVecBytes, kernel_area * elem_bytes));
    const int row_q = vec_elems / std::gcd(vec_elems, static_cast<int>(out_w));
    const int64_t row_ch_bytes = col_w * kernel_area * elem_bytes;
    if (kh > sh) {
      row_tile = static_cast<int>(std::min<int64_t>(
          out_h, ceil_div(kHaloRowMultiple * (kh - 1), row_q) * row_q));
      const int64_t row_tbl_b = has_tables ? static_cast<int64_t>(row_tile) *
              max_cov_h * static_cast<int64_t>(sizeof(int))
                                           : 0;
      const int64_t data_budget = std::max<int64_t>(
          kVecBytes, target_slm - zero_b - col_tbl_b - row_tbl_b);
      const int in_r = static_cast<int>(ceil_div(row_tile + kh - 1, sh));
      const int64_t max_ch = data_budget /
          std::max<int64_t>(1, static_cast<int64_t>(in_r) * row_ch_bytes);
      const int64_t min_ch_req = std::min<int64_t>(
          channels,
          std::max<int64_t>(
              ch_q, ceil_div(kMinChTileBytes, kernel_area * elem_bytes)));
      const int64_t min_ch =
          min_ch_req < channels ? ceil_div(min_ch_req, ch_q) * ch_q : channels;
      if (max_ch >= min_ch) {
        ch_tile = static_cast<int>(std::min<int64_t>(
            channels,
            max_ch < channels ? std::max<int64_t>(ch_q, (max_ch / ch_q) * ch_q)
                              : channels));
      } else {
        ch_tile = static_cast<int>(min_ch);
        const int max_in_r = static_cast<int>(std::max<int64_t>(
            1, data_budget / std::max<int64_t>(1, ch_tile * row_ch_bytes)));
        row_tile = static_cast<int>(std::min<int64_t>(
            out_h,
            std::max<int64_t>(row_q, ((max_in_r * sh) / row_q) * row_q)));
      }
    } else {
      const int64_t data_budget =
          std::max<int64_t>(kVecBytes, target_slm - zero_b - col_tbl_b);
      ch_tile = static_cast<int>(std::min<int64_t>(
          channels,
          std::max<int64_t>(
              ch_q,
              ((data_budget / std::max<int64_t>(1, row_ch_bytes)) / ch_q) *
                  ch_q)));
      const int64_t ch_row_bytes = static_cast<int64_t>(ch_tile) * row_ch_bytes;
      const int max_in_r = static_cast<int>(std::max<int64_t>(
          1, data_budget / std::max<int64_t>(1, ch_row_bytes)));
      row_tile = static_cast<int>(std::min<int64_t>(
          out_h, std::max<int64_t>(row_q, ((max_in_r * sh) / row_q) * row_q)));
    }
    const int num_rt = static_cast<int>(ceil_div(out_h, row_tile));
    int actual_in_r = 0;
    for (int i = 0; i < num_rt; ++i) {
      actual_in_r = std::max(
          actual_in_r,
          input_rows_for_slice(
              i * row_tile,
              std::min<int>(out_h, (i + 1) * row_tile),
              kh,
              sh,
              ph,
              col_h));
    }
    slm_vecs = static_cast<int>(std::max<int64_t>(
        1,
        actual_in_r * col_w *
            (static_cast<int64_t>(ch_tile) * kernel_area * elem_bytes /
             kVecBytes)));
  }
  const int num_ch_tiles = static_cast<int>(ceil_div(channels, ch_tile));
  const int num_row_tiles = static_cast<int>(ceil_div(out_h, row_tile));
  const int64_t num_tasks = batch_size * num_ch_tiles * num_row_tiles;
  const int64_t slm_bytes_i64 =
      compute_tile_slm_bytes(slm_vecs, out_w, row_tile, max_cov_h, max_cov_w);
  if (slm_bytes_i64 > dev_slm || num_tasks >= (int64_t(1) << 31)) {
    return has_tables ? retry_dynamic() : false;
  }
  const size_t slm_bytes = static_cast<size_t>(slm_bytes_i64);

  const int tail_ch = static_cast<int>(channels) - (num_ch_tiles - 1) * ch_tile;
  const int tail_rows =
      static_cast<int>(out_h) - (num_row_tiles - 1) * row_tile;
  const int full_ch_vecs = static_cast<int>(ceil_div(
      static_cast<int64_t>(ch_tile) * kernel_area * elem_bytes, kVecBytes));
  const int tail_ch_vecs = static_cast<int>(ceil_div(
      static_cast<int64_t>(tail_ch) * kernel_area * elem_bytes, kVecBytes));
  const int full_out_vecs = static_cast<int>(row_tile * out_w / vec_elems);
  const int tail_out_vecs = static_cast<int>(tail_rows * out_w / vec_elems);
  const int out_vecs_per_ch = static_cast<int>(out_h * out_w / vec_elems);
  const int slm_row_vecs = is_channel_last
      ? static_cast<int>(
            static_cast<int64_t>(ch_tile) * kernel_area * elem_bytes /
            kVecBytes)
      : 1;
  const int global_row_vecs = is_channel_last
      ? static_cast<int>(col_channels * elem_bytes / kVecBytes)
      : 1;
  const int slm_row_elems = slm_row_vecs * vec_elems;
  Col2ImTileParams p{
      static_cast<const char*>(input.const_data_ptr()),
      static_cast<char*>(output.data_ptr()),
      static_cast<int>(channels),
      static_cast<int>(out_h),
      static_cast<int>(out_w),
      static_cast<int>(col_h),
      static_cast<int>(col_w),
      static_cast<int>(kh),
      static_cast<int>(kw),
      static_cast<int>(sh),
      static_cast<int>(sw),
      static_cast<int>(ph),
      static_cast<int>(pw),
      static_cast<int>(num_blocks),
      static_cast<int>(kernel_area),
      static_cast<int>(col_channels),
      is_channel_last ? 1 : 0,
      ch_tile,
      row_tile,
      num_ch_tiles,
      num_row_tiles,
      wg_size,
      slm_vecs,
      slot_vecs,
      slm_row_vecs,
      global_row_vecs,
      full_ch_vecs,
      tail_ch_vecs,
      full_out_vecs,
      tail_out_vecs,
      out_vecs_per_ch,
      is_channel_last ? static_cast<int>(kw)
                      : static_cast<int>(kw * num_blocks),
      is_channel_last ? 1 : static_cast<int>(num_blocks),
      is_channel_last ? static_cast<int>(col_w) * slm_row_elems
                      : static_cast<int>(col_w),
      is_channel_last ? slm_row_elems : 1,
      is_channel_last ? static_cast<int>(kernel_area)
                      : static_cast<int>(kernel_area * num_blocks),
      U32Divider(out_w),
      U32Divider(sh),
      U32Divider(sw),
      U32Divider(full_out_vecs),
      U32Divider(tail_out_vecs),
      U32Divider(slot_vecs),
      U32Divider(kernel_area),
      U32Divider(kw),
      U32Divider(full_ch_vecs),
      U32Divider(tail_ch_vecs)};

  const bool launched = dtype == at::kHalf
      ? dispatch_col2im_tiled<c10::Half>(cover_cls, p, num_tasks, slm_bytes)
      : (dtype == at::kBFloat16 ? dispatch_col2im_tiled<c10::BFloat16>(
                                      cover_cls, p, num_tasks, slm_bytes)
                                : dispatch_col2im_tiled<float>(
                                      cover_cls, p, num_tasks, slm_bytes));
  if (!launched && has_tables) {
    // Retry with a zero-table dynamic plan if the unrolled cover kernel
    // exceeded getKernelMaxWorkGroupSize due to register pressure.
    return retry_dynamic();
  }
  return launched;
}

} // namespace

void col2im_kernel(
    Tensor& output,
    const Tensor& input_,
    IntArrayRef output_size,
    IntArrayRef kernel_size,
    IntArrayRef dilation,
    IntArrayRef padding,
    IntArrayRef stride) {
  TORCH_CHECK(
      output_size.size() == 2,
      "It is expected output_size equals to 2, but got size ",
      output_size.size());

  TORCH_CHECK(
      kernel_size.size() == 2,
      "It is expected kernel_size equals to 2, but got size ",
      kernel_size.size());

  TORCH_CHECK(
      dilation.size() == 2,
      "It is expected dilation equals to 2, but got size ",
      dilation.size());

  TORCH_CHECK(
      padding.size() == 2,
      "It is expected padding equals to 2, but got size ",
      padding.size());

  TORCH_CHECK(
      stride.size() == 2,
      "It is expected stride equals to 2, but got size ",
      stride.size());

  auto output_height = output_size[0];
  auto output_width = output_size[1];
  auto kernel_height = kernel_size[0];
  auto kernel_width = kernel_size[1];
  auto dilation_height = dilation[0];
  auto dilation_width = dilation[1];
  auto pad_height = padding[0];
  auto pad_width = padding[1];
  auto stride_height = stride[0];
  auto stride_width = stride[1];

  col2im_shape_check(
      input_,
      Tensor(),
      output_height,
      output_width,
      kernel_height,
      kernel_width,
      dilation_height,
      dilation_width,
      pad_height,
      pad_width,
      stride_height,
      stride_width);

  bool batched_input = true;
  // Snapshot aliased input (e.g. contiguous out=self whose output grows on
  // resize_()) before unsqueeze()/output.resize_() can overwrite its storage.
  Tensor input = output.is_alias_of(input_)
      ? input_.clone(at::MemoryFormat::Contiguous)
      : input_;
  if (input.dim() == 2) {
    batched_input = false;
    input = input.unsqueeze(0);
  }

  auto batch_size = input.size(0);
  auto n_input_plane = input.size(1);
  auto num_blocks = input.size(2);
  auto n_output_plane = n_input_plane / (kernel_width * kernel_height);

  output.resize_({batch_size, n_output_plane, output_height, output_width});

  if (try_col2im_fast_path(
          input,
          output,
          output_height,
          output_width,
          kernel_height,
          kernel_width,
          dilation_height,
          dilation_width,
          pad_height,
          pad_width,
          stride_height,
          stride_width)) {
    if (!batched_input) {
      output.resize_({n_output_plane, output_height, output_width});
    }
    return;
  }

  bool is_permuted = false;
  if (!input.is_contiguous()) {
    if (input.stride(1) == 1 && input.stride(2) == n_input_plane &&
        (batch_size == 1 || input.stride(0) == n_input_plane * num_blocks)) {
      is_permuted = true;
    } else {
      input = input.contiguous();
    }
  }

  AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND3(
      at::ScalarType::BFloat16,
      at::ScalarType::Half,
      at::ScalarType::Bool,
      input.scalar_type(),
      "col2im_xpu",
      [&] {
        auto height_col = (output_height + 2 * pad_height -
                           (dilation_height * (kernel_height - 1) + 1)) /
                stride_height +
            1;
        auto width_col = (output_width + 2 * pad_width -
                          (dilation_width * (kernel_width - 1) + 1)) /
                stride_width +
            1;
        const int64_t col_batch_stride =
            batch_size > 1 ? input.stride(0) : n_input_plane * num_blocks;
        const int64_t im_batch_stride = batch_size > 1
            ? output.stride(0)
            : n_output_plane * output_height * output_width;

        col2im_kernel<scalar_t>(
            input.const_data_ptr<scalar_t>(),
            batch_size,
            n_output_plane,
            output_height,
            output_width,
            height_col,
            width_col,
            kernel_height,
            kernel_width,
            pad_height,
            pad_width,
            stride_height,
            stride_width,
            dilation_height,
            dilation_width,
            col_batch_stride,
            im_batch_stride,
            is_permuted,
            output.data_ptr<scalar_t>());

        if (!batched_input) {
          output.resize_({n_output_plane, output_height, output_width});
        }
      });
}

} // namespace at::native::xpu
