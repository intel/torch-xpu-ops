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

#include <ATen/Dispatch.h>
#include <ATen/OpMathType.h>

#include <ATen/native/im2col_shape_check.h>
#include <ATen/xpu/XPUContext.h>
#include <comm/SYCLContext.h>
#include <comm/SYCLHelpers.h>

#include <ATen/native/xpu/sycl/Col2ImKernel.h>
#include <ATen/native/xpu/sycl/IntegerDivider.h>
#include <ATen/native/xpu/sycl/MemoryAccessUtils.h>

#include <algorithm>
#include <array>
#include <map>
#include <numeric>
#include <vector>

namespace at::native::xpu {

// ---------------------------------------------------------------------------
// Batched fallback/general kernel parameterized by IndexT (uint32_t uses fast
// IntDivider, int64_t serves as the 64-bit fallback for out-of-range shapes).
// Supports both contiguous [N, CK, L] and direct permuted [N, L, CK] inputs.
// ---------------------------------------------------------------------------

template <typename T, typename IndexT, bool IsPermuted>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void col2im_ff_kernel(
    const T* in_data,
    const IndexT total_threads,
    const IndexT channels,
    const IndexT output_height,
    const IndexT output_width,
    const IndexT kernel_h,
    const IndexT kernel_w,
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
    T* out_data) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  const IndexT id = static_cast<IndexT>(item.get_global_id(0));
  if (id >= total_threads) {
    return;
  }

  const auto w_dm = div_width.divmod(id);
  const IndexT w_im = w_dm.mod + pad_w;
  const auto h_dm = div_height.divmod(w_dm.div);
  const IndexT h_im = h_dm.mod + pad_h;
  const auto c_dm = div_channels.divmod(h_dm.div);
  const IndexT c_im = c_dm.mod;
  const IndexT batch_idx = c_dm.div;

  const IndexT w_col_start = (w_im < kernel_extent_w)
      ? static_cast<IndexT>(0)
      : div_stride_w.div(w_im - kernel_extent_w) + static_cast<IndexT>(1);
  const IndexT w_col_end =
      std::min(div_stride_w.div(w_im) + static_cast<IndexT>(1), output_width);
  const IndexT h_col_start = (h_im < kernel_extent_h)
      ? static_cast<IndexT>(0)
      : div_stride_h.div(h_im - kernel_extent_h) + static_cast<IndexT>(1);
  const IndexT h_col_end =
      std::min(div_stride_h.div(h_im) + static_cast<IndexT>(1), output_height);

  const size_t col_channels =
      static_cast<size_t>(channels) * kernel_h * kernel_w;
  const size_t num_blocks = static_cast<size_t>(output_height) * output_width;
  const T* batch_in =
      in_data + static_cast<size_t>(batch_idx) * col_channels * num_blocks;

  using opmath_t = at::opmath_type<T>;
  opmath_t val = static_cast<opmath_t>(0);
  const IndexT c_kh_base = c_im * kernel_h;
  for (IndexT h_col = h_col_start; h_col < h_col_end; ++h_col) {
    const auto hk_dm = div_dilation_h.divmod(h_im - h_col * stride_h);
    if (hk_dm.mod == static_cast<IndexT>(0)) {
      const IndexT ck_h_base = (c_kh_base + hk_dm.div) * kernel_w;
      const IndexT l_h_base = h_col * output_width;
      for (IndexT w_col = w_col_start; w_col < w_col_end; ++w_col) {
        const auto wk_dm = div_dilation_w.divmod(w_im - w_col * stride_w);
        if (wk_dm.mod == static_cast<IndexT>(0)) {
          const size_t ck_idx = static_cast<size_t>(ck_h_base + wk_dm.div);
          const size_t l_idx = static_cast<size_t>(l_h_base + w_col);
          size_t data_col_index;
          if constexpr (IsPermuted) {
            data_col_index = l_idx * col_channels + ck_idx;
          } else {
            data_col_index = ck_idx * num_blocks + l_idx;
          }
          val += static_cast<opmath_t>(batch_in[data_col_index]);
        }
      }
    }
  }
  out_data[id] = static_cast<T>(val);
}

inline bool can_use_32bit_dividers(
    int64_t batch_size,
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
  constexpr int64_t kMaxInt = (int64_t(1) << 30) - 1;
  if (batch_size <= 0 || channels <= 0 || height <= 0 || width <= 0 ||
      output_height <= 0 || output_width <= 0 || kernel_h <= 0 ||
      kernel_w <= 0 || stride_h <= 0 || stride_w <= 0 || dilation_h <= 0 ||
      dilation_w <= 0 || pad_h < 0 || pad_w < 0) {
    return false;
  }
  if (batch_size > kMaxInt || channels > kMaxInt || height > kMaxInt ||
      width > kMaxInt || output_height > kMaxInt || output_width > kMaxInt ||
      kernel_h > kMaxInt || kernel_w > kMaxInt || pad_h > kMaxInt ||
      pad_w > kMaxInt || stride_h > kMaxInt || stride_w > kMaxInt ||
      dilation_h > kMaxInt || dilation_w > kMaxInt) {
    return false;
  }
  if (height + pad_h > kMaxInt || width + pad_w > kMaxInt) {
    return false;
  }
  if (kernel_h - 1 > kMaxInt / dilation_h ||
      kernel_w - 1 > kMaxInt / dilation_w) {
    return false;
  }
  const int64_t kernel_extent_h = (kernel_h - 1) * dilation_h + 1;
  const int64_t kernel_extent_w = (kernel_w - 1) * dilation_w + 1;
  if (kernel_extent_h > kMaxInt || kernel_extent_w > kMaxInt) {
    return false;
  }
  if (channels > kMaxInt / kernel_h ||
      channels * kernel_h > kMaxInt / kernel_w ||
      output_height > kMaxInt / output_width) {
    return false;
  }
  constexpr int64_t kMaxDiv = (int64_t(1) << 31) - 1;
  if (height > kMaxDiv / width || channels > kMaxDiv / (height * width) ||
      batch_size > kMaxDiv / (channels * height * width)) {
    return false;
  }
  return true;
}

template <typename T, typename IndexT, bool IsPermuted>
static void launch_col2im_ff(
    const T* data_col,
    const int64_t total_threads,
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
    T* data_im) {
  using Divider = at::detail::IntDivider<IndexT>;
  const int64_t local_range = at::xpu::getKernelMaxWorkGroupSize<
      col2im_ff_kernel<T, IndexT, IsPermuted>>();
  const int64_t global_range =
      ((total_threads + local_range - 1) / local_range) * local_range;
  const int64_t kernel_extent_h = (kernel_h - 1) * dilation_h + 1;
  const int64_t kernel_extent_w = (kernel_w - 1) * dilation_w + 1;
  sycl_kernel_submit<col2im_ff_kernel<T, IndexT, IsPermuted>>(
      ::sycl::range<1>(global_range),
      ::sycl::range<1>(local_range),
      at::xpu::getCurrentXPUStream(),
      0,
      data_col,
      static_cast<IndexT>(total_threads),
      static_cast<IndexT>(channels),
      static_cast<IndexT>(output_height),
      static_cast<IndexT>(output_width),
      static_cast<IndexT>(kernel_h),
      static_cast<IndexT>(kernel_w),
      static_cast<IndexT>(pad_h),
      static_cast<IndexT>(pad_w),
      static_cast<IndexT>(stride_h),
      static_cast<IndexT>(stride_w),
      static_cast<IndexT>(kernel_extent_h),
      static_cast<IndexT>(kernel_extent_w),
      Divider(static_cast<IndexT>(width)),
      Divider(static_cast<IndexT>(height)),
      Divider(static_cast<IndexT>(channels)),
      Divider(static_cast<IndexT>(stride_h)),
      Divider(static_cast<IndexT>(stride_w)),
      Divider(static_cast<IndexT>(dilation_h)),
      Divider(static_cast<IndexT>(dilation_w)),
      data_im);
}

template <typename T>
static void col2im_ff_launch(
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
    const bool is_permuted,
    T* data_im) {
  const int64_t total_threads = batch_size * channels * width * height;
  if (total_threads == 0) {
    return;
  }
  auto dispatch = [&](auto idx_tag) {
    using IndexT = decltype(idx_tag);
    if (is_permuted) {
      launch_col2im_ff<T, IndexT, true>(
          data_col,
          total_threads,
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
          data_im);
    } else {
      launch_col2im_ff<T, IndexT, false>(
          data_col,
          total_threads,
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
          data_im);
    }
  };
  if (can_use_32bit_dividers(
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
          dilation_w)) {
    dispatch(uint32_t{});
  } else {
    dispatch(int64_t{});
  }
}

// ---------------------------------------------------------------------------
// Fast path: single-launch Shared Local Memory (SLM)-staged tiles with
// 16-byte aligned output stores
// ---------------------------------------------------------------------------

namespace col2im_detail {

using Vec16B = memory::aligned_vector<uint32_t, 4>;
using U32Divider = at::detail::IntDivider<uint32_t>;

constexpr int kSubgroupSize = 32;
constexpr int kVecBytes = 16;
constexpr int kVecShift = 4;
constexpr uint32_t kVecAlignMask = kVecBytes - 1;
constexpr int kCacheLineBytes = 64;
// Sentinel offset for out-of-bounds window entries; clamped to zero slot.
constexpr uint32_t kInvalidOffset = 1u << 28;
constexpr int kLoadUnroll = 4;
constexpr int64_t kMinPermutedChannelBytes = 256;
constexpr int kMaxRowTiles = 4096;
constexpr int kMaxCandidateLinearSteps = 64;
constexpr int kLinearPrefixSteps = 32;
constexpr size_t kPlanCacheLimit = 1024;
constexpr double kCostTolerance = 1.03;

// Parameters for col2im_tiled_kernel_impl: each work-group handles one
// (batch, channel_tile, row_tile) task staged in SLM (slm_tile_vecs 16-byte
// vectors + 1 zero-fill vector at index slm_tile_vecs, followed by 1-D
// per-axis offset tables of length out_width*kMaxCoverW +
// rows_per_tile*kMaxCoverH).
struct Col2ImTileParams {
  const char* in_ptr;
  char* out_ptr;
  int batch_size;
  int channels;
  int out_height;
  int out_width;
  int col_height;
  int col_width;
  int kernel_h;
  int kernel_w;
  int stride_h;
  int stride_w;
  int pad_h;
  int pad_w;
  int num_blocks; // col_height * col_width
  int kernel_area; // kernel_h * kernel_w
  int col_channels; // channels * kernel_area
  int is_permuted; // 0 = contiguous [N, CK, L], 1 = permuted [N, L, CK]
  int channels_per_tile;
  int rows_per_tile;
  int num_channel_tiles;
  int num_row_tiles;
  int wg_size;
  int slm_tile_vecs; // Number of 16-byte data vectors in SLM tile
  int slm_row_vecs; // Permuted SLM row stride in 16-byte vectors
  int global_row_vecs; // Permuted global row stride in 16-byte vectors
  // 16-byte vectors per row for full / tail channel tiles
  int full_ch_vecs;
  int tail_ch_vecs;
  // Output 16-byte vectors per channel for full / tail row tiles
  int full_out_vecs;
  int tail_out_vecs;
  // SLM element strides along (kh, kw, col_h, col_w, channel)
  int slm_kh_stride;
  int slm_kw_stride;
  int slm_oh_stride;
  int slm_ow_stride;
  int slm_ch_stride;
  int out_vecs_per_ch; // (out_height * out_width) / vec_elems
  U32Divider div_out_width;
  U32Divider div_stride_h;
  U32Divider div_stride_w;
  U32Divider div_full_out_vecs;
  U32Divider div_tail_out_vecs;
  U32Divider div_full_ch_vecs;
  U32Divider div_tail_ch_vecs;
};

template <typename T>
inline void load_tile_to_slm(
    const Col2ImTileParams& params,
    uint32_t local_id,
    uint32_t batch_idx,
    uint32_t ch_start,
    uint32_t valid_ch,
    uint32_t row_start,
    uint32_t valid_rows,
    bool is_last_ch_tile,
    Vec16B* RESTRICT slm_tile,
    uint32_t& slm_base_elem,
    uint32_t& col_h_base) {
  constexpr int kElemBytes = sizeof(T);
  const uint32_t wg_size = static_cast<uint32_t>(params.wg_size);
  slm_base_elem = 0;
  col_h_base = 0;

  if (!params.is_permuted) {
    const size_t byte_offset =
        (static_cast<size_t>(batch_idx) * params.col_channels +
         static_cast<size_t>(ch_start) * params.kernel_area) *
        static_cast<size_t>(params.num_blocks) * kElemBytes;
    const uint32_t misalign =
        (reinterpret_cast<uintptr_t>(params.in_ptr) + byte_offset) &
        kVecAlignMask;
    const Vec16B* RESTRICT src_vecs = reinterpret_cast<const Vec16B*>(
        params.in_ptr + (byte_offset - misalign));
    slm_base_elem = misalign / kElemBytes;
    const uint32_t total_vecs =
        (misalign +
         valid_ch * params.kernel_area * params.num_blocks * kElemBytes +
         kVecAlignMask) >>
        kVecShift;
    for (uint32_t base = local_id; base < total_vecs;
         base += wg_size * kLoadUnroll) {
      std::array<Vec16B, kLoadUnroll> loaded{};
#pragma unroll
      for (int u = 0; u < kLoadUnroll; ++u) {
        const uint32_t idx = base + u * wg_size;
        if (idx < total_vecs) {
          loaded[u] = src_vecs[idx];
        }
      }
#pragma unroll
      for (int u = 0; u < kLoadUnroll; ++u) {
        const uint32_t idx = base + u * wg_size;
        if (idx < total_vecs) {
          slm_tile[idx] = loaded[u];
        }
      }
    }
  } else {
    const int min_num =
        static_cast<int>(row_start) + params.pad_h - (params.kernel_h - 1);
    const uint32_t col_h_lo = min_num > 0
        ? params.div_stride_h.div(
              static_cast<uint32_t>(min_num + params.stride_h - 1))
        : 0u;
    const uint32_t col_h_hi = std::min<uint32_t>(
        static_cast<uint32_t>(params.col_height - 1),
        params.div_stride_h.div(row_start + valid_rows - 1 + params.pad_h));
    const uint32_t num_rows = col_h_hi >= col_h_lo
        ? (col_h_hi - col_h_lo + 1u) * static_cast<uint32_t>(params.col_width)
        : 0u;
    col_h_base = col_h_lo;
    const uint32_t first_block =
        col_h_lo * static_cast<uint32_t>(params.col_width);
    const uint32_t ch_vecs = static_cast<uint32_t>(
        is_last_ch_tile ? params.tail_ch_vecs : params.full_ch_vecs);
    const U32Divider div_ch_vecs =
        is_last_ch_tile ? params.div_tail_ch_vecs : params.div_full_ch_vecs;
    const uint32_t total_vecs = num_rows * ch_vecs;
    const Vec16B* RESTRICT src_vecs =
        reinterpret_cast<const Vec16B*>(params.in_ptr);
    const size_t ch_vec_start =
        (static_cast<size_t>(ch_start) * params.kernel_area * kElemBytes) >>
        kVecShift;

    for (uint32_t base = local_id; base < total_vecs;
         base += wg_size * kLoadUnroll) {
      std::array<Vec16B, kLoadUnroll> loaded{};
#pragma unroll
      for (int u = 0; u < kLoadUnroll; ++u) {
        const uint32_t idx = base + u * wg_size;
        if (idx < total_vecs) {
          const auto divmod = div_ch_vecs.divmod(idx);
          const size_t global_row =
              static_cast<size_t>(batch_idx) * params.num_blocks + first_block +
              divmod.div;
          loaded[u] = src_vecs
              [global_row * params.global_row_vecs + ch_vec_start + divmod.mod];
        }
      }
#pragma unroll
      for (int u = 0; u < kLoadUnroll; ++u) {
        const uint32_t idx = base + u * wg_size;
        if (idx < total_vecs) {
          const auto divmod = div_ch_vecs.divmod(idx);
          slm_tile[divmod.div * params.slm_row_vecs + divmod.mod] = loaded[u];
        }
      }
    }
  }
}

template <int kMaxCoverH, int kMaxCoverW>
inline void build_axis_offset_tables(
    const Col2ImTileParams& params,
    uint32_t local_id,
    uint32_t row_start,
    uint32_t valid_rows,
    uint32_t col_h_base,
    int* RESTRICT slm_table) {
  const uint32_t wg_size = static_cast<uint32_t>(params.wg_size);
  const uint32_t out_w = static_cast<uint32_t>(params.out_width);

  // Column-axis offset table: [out_width * kMaxCoverW]
  for (uint32_t entry = local_id; entry < out_w * kMaxCoverW;
       entry += wg_size) {
    const uint32_t col_idx = entry / kMaxCoverW;
    const uint32_t w_cover = entry - col_idx * kMaxCoverW;
    const uint32_t padded_col = col_idx + static_cast<uint32_t>(params.pad_w);
    const auto divmod = params.div_stride_w.divmod(padded_col);
    const int col_w = static_cast<int>(divmod.div) - static_cast<int>(w_cover);
    const uint32_t kw =
        divmod.mod + w_cover * static_cast<uint32_t>(params.stride_w);
    const bool valid = static_cast<uint32_t>(col_w) <
            static_cast<uint32_t>(params.col_width) &&
        kw < static_cast<uint32_t>(params.kernel_w);
    slm_table[entry] = valid
        ? static_cast<int>(
              kw * params.slm_kw_stride +
              static_cast<uint32_t>(col_w) * params.slm_ow_stride)
        : static_cast<int>(kInvalidOffset);
  }

  // Row-axis offset table: [valid_rows * kMaxCoverH]
  for (uint32_t entry = local_id; entry < valid_rows * kMaxCoverH;
       entry += wg_size) {
    const uint32_t row_idx = entry / kMaxCoverH;
    const uint32_t h_cover = entry - row_idx * kMaxCoverH;
    const uint32_t padded_row =
        row_start + row_idx + static_cast<uint32_t>(params.pad_h);
    const auto divmod = params.div_stride_h.divmod(padded_row);
    const int col_h = static_cast<int>(divmod.div) - static_cast<int>(h_cover);
    const uint32_t kh =
        divmod.mod + h_cover * static_cast<uint32_t>(params.stride_h);
    const bool valid = static_cast<uint32_t>(col_h) <
            static_cast<uint32_t>(params.col_height) &&
        kh < static_cast<uint32_t>(params.kernel_h);
    slm_table[out_w * kMaxCoverW + entry] = valid
        ? static_cast<int>(
              kh * params.slm_kh_stride +
              (static_cast<uint32_t>(col_h) - col_h_base) *
                  params.slm_oh_stride)
        : static_cast<int>(kInvalidOffset);
  }
}

struct TilePlan {
  bool valid = false;
  int channels_per_tile = 0;
  int rows_per_tile = 0;
  int wg_size = 0;
  int num_channel_tiles = 0;
  int num_row_tiles = 0;
  int slm_tile_vecs = 0;
};

inline int64_t ceil_div(int64_t a, int64_t b) {
  return (a + b - 1) / b;
}

inline int compute_slm_tile_vecs(
    bool is_permuted,
    int64_t ch_tile,
    int64_t max_in_rows,
    int64_t col_width,
    int64_t kernel_area,
    int64_t num_blocks,
    int64_t elem_bytes) {
  int64_t vecs = 0;
  if (is_permuted) {
    vecs = max_in_rows * col_width *
        (ch_tile * kernel_area * elem_bytes / kVecBytes);
  } else {
    vecs =
        (ch_tile * kernel_area * num_blocks * elem_bytes + 2 * kVecBytes - 2) /
            kVecBytes +
        1;
  }
  return static_cast<int>(std::max<int64_t>(1, vecs));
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

inline std::vector<int> bounded_candidates(int step, int limit, int full_dim) {
  std::vector<int> vals;
  if (step <= 0 || limit <= 0) {
    return vals;
  }
  if (limit >= step) {
    const int top_mult = (limit / step) * step;
    const int count = limit / step;
    if (count <= kMaxCandidateLinearSteps) {
      for (int v = step; v <= top_mult; v += step) {
        vals.push_back(v);
      }
    } else {
      for (int i = 1; i <= kLinearPrefixSteps; ++i) {
        vals.push_back(i * step);
      }
      for (int v = kLinearPrefixSteps * step; v < top_mult;) {
        int next =
            std::min(top_mult, std::max(v + step, (v * 5 / 4) / step * step));
        if (next <= v) {
          next = std::min(top_mult, v + step);
        }
        vals.push_back(next);
        v = next;
      }
    }
  }
  if (full_dim > 0 && full_dim <= limit && full_dim % step != 0) {
    vals.push_back(full_dim);
  }
  return vals;
}

inline double compute_wg_iter_overhead(
    int channels,
    int out_height,
    int out_width,
    int vec_elems,
    int ch_tile,
    int num_ch_tiles,
    int row_tile,
    int num_row_tiles,
    int wg_size) {
  const int tail_ch = channels - (num_ch_tiles - 1) * ch_tile;
  const int tail_rows = out_height - (num_row_tiles - 1) * row_tile;
  const int ch_sizes[2] = {ch_tile, tail_ch};
  const int64_t ch_counts[2] = {num_ch_tiles - 1, 1};
  const int row_sizes[2] = {row_tile, tail_rows};
  const int64_t row_counts[2] = {num_row_tiles - 1, 1};
  int64_t work_item_iters = 0;
  for (int a = 0; a < 2; ++a) {
    for (int b = 0; b < 2; ++b) {
      const int64_t num_vecs = static_cast<int64_t>(ch_sizes[a]) *
          row_sizes[b] * out_width / vec_elems;
      work_item_iters +=
          ch_counts[a] * row_counts[b] * ceil_div(num_vecs, wg_size) * wg_size;
    }
  }
  const int64_t total_vecs =
      static_cast<int64_t>(channels) * out_height * out_width / vec_elems;
  return static_cast<double>(work_item_iters) / static_cast<double>(total_vecs);
}

inline int compute_max_input_rows(
    int out_height,
    int row_tile,
    int num_row_tiles,
    int kernel_h,
    int stride_h,
    int pad_h,
    int col_height,
    int64_t* total_rows_out = nullptr) {
  int max_in_rows = 0;
  int64_t total_rows = 0;
  for (int i = 0; i < num_row_tiles; ++i) {
    const int slice_rows = input_rows_for_slice(
        i * row_tile,
        std::min(out_height, (i + 1) * row_tile),
        kernel_h,
        stride_h,
        pad_h,
        col_height);
    max_in_rows = std::max(max_in_rows, slice_rows);
    total_rows += slice_rows;
  }
  if (total_rows_out != nullptr) {
    *total_rows_out = total_rows;
  }
  return max_in_rows;
}

// Select (channels_per_tile, rows_per_tile, wg_size) balancing halo overlap,
// work-item tail efficiency, and full-GPU effective occupancy (combining
// XVE thread-slot / SLM residency per Xe-core with multi-wave fill across all
// Xe-cores).
inline TilePlan make_tile_plan(
    bool is_permuted,
    int batch_size,
    int channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int pad_h,
    int out_height,
    int out_width,
    int col_height,
    int col_width,
    int elem_bytes,
    int max_cover_h,
    int max_cover_w,
    int64_t dev_slm_bytes,
    int64_t num_xe_cores,
    int64_t slots_per_core,
    int max_wg_cand) {
  const bool has_tables = max_cover_h > 0 && max_cover_w > 0;
  const int64_t zero_slot_bytes = has_tables ? kVecBytes : 0;
  const int64_t col_table_bytes = has_tables ? static_cast<int64_t>(out_width) *
          max_cover_w * static_cast<int64_t>(sizeof(int))
                                             : 0;
  const int64_t min_row_table_bytes = has_tables
      ? static_cast<int64_t>(max_cover_h) * static_cast<int64_t>(sizeof(int))
      : 0;
  const int64_t max_tile_bytes =
      dev_slm_bytes - zero_slot_bytes - col_table_bytes - min_row_table_bytes;
  if (max_tile_bytes <= 0 || max_wg_cand < kSubgroupSize) {
    return TilePlan{};
  }

  const int kernel_area = kernel_h * kernel_w;
  const int num_blocks = col_height * col_width;
  const int vec_elems = kVecBytes / elem_bytes;
  // Align contiguous channel tiles to whole 64-byte output cache lines.
  int ch_quantum = static_cast<int>(
      kCacheLineBytes /
      std::gcd<int64_t>(
          kCacheLineBytes,
          static_cast<int64_t>(out_height) * out_width * elem_bytes));
  int row_quantum = out_height;
  if (is_permuted) {
    ch_quantum = static_cast<int>(
        kVecBytes /
        std::gcd<int64_t>(
            kVecBytes, static_cast<int64_t>(kernel_area) * elem_bytes));
    row_quantum = vec_elems / std::gcd(vec_elems, out_width);
  }

  const int64_t unit_ch_bytes = is_permuted
      ? static_cast<int64_t>(col_width) * kernel_area * elem_bytes
      : static_cast<int64_t>(kernel_area) * num_blocks * elem_bytes;
  const int64_t ch_budget =
      is_permuted ? max_tile_bytes : (max_tile_bytes - kVecBytes);
  if (unit_ch_bytes <= 0 || ch_budget <= 0) {
    return TilePlan{};
  }
  const int max_ch =
      static_cast<int>(std::min<int64_t>(channels, ch_budget / unit_ch_bytes));
  if (max_ch < 1) {
    return TilePlan{};
  }
  const int64_t max_rows_for_table = has_tables
      ? ((dev_slm_bytes - zero_slot_bytes - col_table_bytes) /
         static_cast<int64_t>(sizeof(int))) /
          std::max(1, max_cover_h)
      : static_cast<int64_t>(out_height);
  if (max_rows_for_table < 1) {
    return TilePlan{};
  }
  const int max_rows =
      static_cast<int>(std::min<int64_t>(out_height, max_rows_for_table));

  std::vector<int> ch_cands = bounded_candidates(ch_quantum, max_ch, channels);
  std::vector<int> row_cands;
  if (is_permuted) {
    row_cands = bounded_candidates(row_quantum, max_rows, out_height);
  } else if (out_height <= max_rows) {
    row_cands.push_back(out_height);
  }
  if (ch_cands.empty() || row_cands.empty()) {
    return TilePlan{};
  }

  const int64_t min_ch_bytes = is_permuted
      ? std::min<int64_t>(
            static_cast<int64_t>(channels) * kernel_area * elem_bytes,
            kMinPermutedChannelBytes)
      : unit_ch_bytes;
  // Kernels are compiled with automatic large register file mode, which halves
  // concurrent XVE threads per XVE; latency hiding saturates at half the
  // nominal slot count, while higher active_sgs still wins tie-breaks.
  const double sat_slots_per_core =
      static_cast<double>(std::max<int64_t>(1, slots_per_core / 2));

  struct PlanCandidate {
    double cost;
    int64_t active_sgs;
    int wg_size;
    int ch_tile;
    int row_tile;
    int64_t tile_bytes;
  };
  std::vector<PlanCandidate> candidates;

  for (int row_tile : row_cands) {
    const int num_row_tiles = static_cast<int>(ceil_div(out_height, row_tile));
    if (num_row_tiles > kMaxRowTiles) {
      continue;
    }
    const int64_t table_bytes = has_tables
        ? (col_table_bytes +
           static_cast<int64_t>(row_tile) * max_cover_h *
               static_cast<int64_t>(sizeof(int)))
        : 0;
    const int64_t row_tile_budget =
        dev_slm_bytes - zero_slot_bytes - table_bytes;
    if (row_tile_budget <= 0) {
      continue;
    }
    int max_in_rows = 1;
    int64_t total_in_blocks = 0;
    if (is_permuted) {
      int64_t total_in_rows = 0;
      max_in_rows = compute_max_input_rows(
          out_height,
          row_tile,
          num_row_tiles,
          kernel_h,
          stride_h,
          pad_h,
          col_height,
          &total_in_rows);
      if (max_in_rows <= 0 ||
          static_cast<int64_t>(max_in_rows) * col_width * min_ch_bytes >
              row_tile_budget) {
        continue;
      }
      total_in_blocks = total_in_rows * col_width;
    }

    for (int ch_tile : ch_cands) {
      if (is_permuted &&
          static_cast<int64_t>(ch_tile) * kernel_area * elem_bytes <
              kMinPermutedChannelBytes &&
          ch_tile < channels) {
        continue;
      }
      const int64_t tile_bytes = is_permuted
          ? static_cast<int64_t>(max_in_rows) * col_width * ch_tile *
              kernel_area * elem_bytes
          : static_cast<int64_t>(ch_tile) * kernel_area * num_blocks *
                  elem_bytes +
              kVecBytes;
      if (tile_bytes > row_tile_budget) {
        break;
      }
      if (tile_bytes <= 0) {
        continue;
      }
      const int num_ch_tiles = static_cast<int>(ceil_div(channels, ch_tile));
      const double halo_factor = is_permuted
          ? static_cast<double>(total_in_blocks) /
              static_cast<double>(std::max(1, num_blocks))
          : 1.0;
      const int slm_tile_vecs = compute_slm_tile_vecs(
          is_permuted,
          ch_tile,
          max_in_rows,
          col_width,
          kernel_area,
          num_blocks,
          elem_bytes);
      const int64_t slm_bytes = compute_tile_slm_bytes(
          slm_tile_vecs, out_width, row_tile, max_cover_h, max_cover_w);
      if (slm_bytes > dev_slm_bytes) {
        continue;
      }
      const int64_t max_wgs_slm =
          std::max<int64_t>(1, dev_slm_bytes / slm_bytes);
      const int64_t total_tasks = static_cast<int64_t>(batch_size) *
          static_cast<int64_t>(num_ch_tiles) *
          static_cast<int64_t>(num_row_tiles);
      for (int wg_size = kSubgroupSize; wg_size <= max_wg_cand;
           wg_size += kSubgroupSize) {
        const double iter_overhead = compute_wg_iter_overhead(
            channels,
            out_height,
            out_width,
            vec_elems,
            ch_tile,
            num_ch_tiles,
            row_tile,
            num_row_tiles,
            wg_size);
        const int64_t sgs_per_wg = wg_size / kSubgroupSize;
        const int64_t wgs_per_core = std::min(
            std::max<int64_t>(1, slots_per_core / sgs_per_wg), max_wgs_slm);
        const int64_t active_sgs =
            std::min<int64_t>(slots_per_core, wgs_per_core * sgs_per_wg);
        const int64_t max_resident_wgs =
            std::max<int64_t>(1, num_xe_cores * wgs_per_core);
        const int64_t waves = ceil_div(total_tasks, max_resident_wgs);
        const double wave_fill = static_cast<double>(total_tasks) /
            static_cast<double>(waves * max_resident_wgs);
        const double core_occ =
            std::min(1.0, static_cast<double>(active_sgs) / sat_slots_per_core);
        const double eff_occ = core_occ * wave_fill;
        candidates.push_back(
            {(halo_factor * iter_overhead) / eff_occ,
             active_sgs,
             wg_size,
             ch_tile,
             row_tile,
             tile_bytes});
      }
    }
  }

  TilePlan plan;
  if (candidates.empty()) {
    return plan;
  }
  double min_cost = candidates[0].cost;
  for (const auto& cand : candidates) {
    min_cost = std::min(min_cost, cand.cost);
  }
  const PlanCandidate* best = nullptr;
  for (const auto& cand : candidates) {
    if (cand.cost > min_cost * kCostTolerance) {
      continue;
    }
    if (!best || cand.active_sgs > best->active_sgs ||
        (cand.active_sgs == best->active_sgs &&
         (cand.wg_size > best->wg_size ||
          (cand.wg_size == best->wg_size &&
           cand.tile_bytes > best->tile_bytes)))) {
      best = &cand;
    }
  }
  plan.valid = true;
  plan.channels_per_tile = best->ch_tile;
  plan.rows_per_tile = best->row_tile;
  plan.wg_size = best->wg_size;
  plan.num_channel_tiles =
      static_cast<int>(ceil_div(channels, plan.channels_per_tile));
  plan.num_row_tiles =
      static_cast<int>(ceil_div(out_height, plan.rows_per_tile));
  const int max_in_rows = is_permuted ? compute_max_input_rows(
                                            out_height,
                                            plan.rows_per_tile,
                                            plan.num_row_tiles,
                                            kernel_h,
                                            stride_h,
                                            pad_h,
                                            col_height)
                                      : 1;
  plan.slm_tile_vecs = compute_slm_tile_vecs(
      is_permuted,
      plan.channels_per_tile,
      max_in_rows,
      col_width,
      kernel_area,
      num_blocks,
      elem_bytes);
  return plan;
}

} // namespace col2im_detail

// Subgroup size 32 keeps 16-byte vector stores aligned across the 32
// work-items of a subgroup for tiled 2-D fold.
template <typename T, int kMaxCoverH, int kMaxCoverW>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (syclexp::sub_group_size<col2im_detail::kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void col2im_tiled_kernel_impl(col2im_detail::Col2ImTileParams params) {
  constexpr int kElemBytes = sizeof(T);
  constexpr int kVecElems = col2im_detail::kVecBytes / kElemBytes;
  using OutVec = memory::aligned_vector<T, kVecElems>;

  auto item = syclext::this_work_item::get_nd_item<1>();
  const uint32_t local_id = static_cast<uint32_t>(item.get_local_id(0));
  const uint32_t group_id = static_cast<uint32_t>(item.get_group(0));
  const uint32_t wg_size = static_cast<uint32_t>(params.wg_size);

  const uint32_t ch_tile_idx = group_id % params.num_channel_tiles;
  const uint32_t rem_group = group_id / params.num_channel_tiles;
  const uint32_t row_tile_idx = rem_group % params.num_row_tiles;
  const uint32_t batch_idx = rem_group / params.num_row_tiles;

  const uint32_t ch_start = ch_tile_idx * params.channels_per_tile;
  const uint32_t valid_ch = std::min<uint32_t>(
      static_cast<uint32_t>(params.channels_per_tile),
      static_cast<uint32_t>(params.channels) - ch_start);
  const uint32_t row_start = row_tile_idx * params.rows_per_tile;
  const uint32_t valid_rows = std::min<uint32_t>(
      static_cast<uint32_t>(params.rows_per_tile),
      static_cast<uint32_t>(params.out_height) - row_start);
  const bool is_last_row_tile =
      row_tile_idx + 1u == static_cast<uint32_t>(params.num_row_tiles);
  const bool is_last_ch_tile =
      ch_tile_idx + 1u == static_cast<uint32_t>(params.num_channel_tiles);
  const uint32_t out_vecs_per_ch = static_cast<uint32_t>(
      is_last_row_tile ? params.tail_out_vecs : params.full_out_vecs);
  const col2im_detail::U32Divider div_out_vecs =
      is_last_row_tile ? params.div_tail_out_vecs : params.div_full_out_vecs;
  const uint32_t zero_slot_elem =
      static_cast<uint32_t>(params.slm_tile_vecs) * kVecElems;
  const uint32_t out_w = static_cast<uint32_t>(params.out_width);

  auto* slm_raw = static_cast<col2im_detail::Vec16B*>(
      syclexp::get_work_group_scratch_memory());
  col2im_detail::Vec16B* RESTRICT slm_tile =
      sycl::address_space_cast<
          sycl::access::address_space::local_space,
          sycl::access::decorated::no>(slm_raw)
          .get();
  int* RESTRICT slm_table =
      reinterpret_cast<int*>(slm_tile + (params.slm_tile_vecs + 1));

  // Phase 1: Stage input tile in SLM, populate zero sentinel slot, and build
  // compact 1-D row/column offset tables.
  uint32_t slm_base_elem = 0;
  uint32_t col_h_base = 0;
  col2im_detail::load_tile_to_slm<T>(
      params,
      local_id,
      batch_idx,
      ch_start,
      valid_ch,
      row_start,
      valid_rows,
      is_last_ch_tile,
      slm_tile,
      slm_base_elem,
      col_h_base);
  if (local_id == 0) {
    col2im_detail::Vec16B zero_vec;
    zero_vec[0] = 0u;
    zero_vec[1] = 0u;
    zero_vec[2] = 0u;
    zero_vec[3] = 0u;
    slm_tile[params.slm_tile_vecs] = zero_vec;
  }
  col2im_detail::build_axis_offset_tables<kMaxCoverH, kMaxCoverW>(
      params, local_id, row_start, valid_rows, col_h_base, slm_table);
  sycl::group_barrier(item.get_group());

  // Phase 2: Accumulate covering windows in ascending (col_h, col_w) order to
  // stay bitwise identical to col2im_ff_kernel, and write 16-byte vectors.
  const T* RESTRICT slm_elems = reinterpret_cast<const T*>(slm_tile);
  const uint32_t total_out_vecs = valid_ch * out_vecs_per_ch;
  const uint32_t row_start_vec = (row_start * out_w) / kVecElems;
  OutVec* RESTRICT out_vecs = reinterpret_cast<OutVec*>(params.out_ptr);

  for (uint32_t vec_idx = local_id; vec_idx < total_out_vecs;
       vec_idx += wg_size) {
    const auto ch_divmod = div_out_vecs.divmod(vec_idx);
    const uint32_t ch_local = ch_divmod.div;
    const uint32_t ch_vec = ch_divmod.mod;
    const auto pixel_divmod = params.div_out_width.divmod(ch_vec * kVecElems);
    uint32_t row_rel = pixel_divmod.div;
    uint32_t col_idx = pixel_divmod.mod;
    const uint32_t ch_slm_base =
        slm_base_elem + ch_local * static_cast<uint32_t>(params.slm_ch_stride);

    OutVec out_vec;
#pragma unroll
    for (int j = 0; j < kVecElems; ++j) {
      std::array<uint32_t, kMaxCoverH> row_offs{};
      std::array<uint32_t, kMaxCoverW> col_offs{};
#pragma unroll
      for (int cover_h = 0; cover_h < kMaxCoverH; ++cover_h) {
        row_offs[cover_h] =
            static_cast<uint32_t>(
                slm_table
                    [out_w * kMaxCoverW + row_rel * kMaxCoverH + cover_h]) +
            ch_slm_base;
      }
#pragma unroll
      for (int cover_w = 0; cover_w < kMaxCoverW; ++cover_w) {
        col_offs[cover_w] =
            static_cast<uint32_t>(slm_table[col_idx * kMaxCoverW + cover_w]);
      }
      using opmath_t = at::opmath_type<T>;
      opmath_t acc = static_cast<opmath_t>(0);
#pragma unroll
      for (int cover_h = kMaxCoverH - 1; cover_h >= 0; --cover_h) {
#pragma unroll
        for (int cover_w = kMaxCoverW - 1; cover_w >= 0; --cover_w) {
          // Valid SLM element offsets are strictly < zero_slot_elem <
          // kInvalidOffset (2^28), whereas any out-of-bounds row or column
          // entry adds kInvalidOffset; clamping to zero_slot_elem safely reads
          // the zero-filled sentinel vector without branching.
          const uint32_t idx =
              std::min(row_offs[cover_h] + col_offs[cover_w], zero_slot_elem);
          acc += static_cast<opmath_t>(slm_elems[idx]);
        }
      }
      out_vec[j] = static_cast<T>(acc);
      ++col_idx;
      if (col_idx == out_w) {
        col_idx = 0;
        ++row_rel;
      }
    }

    const size_t out_vec_idx =
        static_cast<size_t>(batch_idx * params.channels + ch_start + ch_local) *
            params.out_vecs_per_ch +
        row_start_vec + ch_vec;
    out_vecs[out_vec_idx] = out_vec;
  }
}

// Generic dynamic-bound SLM-tiled fallback for kernel/stride combinations
// outside the four unrolled cover classes (e.g. 5x5/s1, (1, k) with k >= 5)
// or wide outputs whose offset tables exceed SLM.
template <typename T>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (syclexp::sub_group_size<col2im_detail::kSubgroupSize>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void col2im_tiled_dynamic_kernel_impl(col2im_detail::Col2ImTileParams params) {
  constexpr int kElemBytes = sizeof(T);
  constexpr int kVecElems = col2im_detail::kVecBytes / kElemBytes;
  using OutVec = memory::aligned_vector<T, kVecElems>;

  auto item = syclext::this_work_item::get_nd_item<1>();
  const uint32_t local_id = static_cast<uint32_t>(item.get_local_id(0));
  const uint32_t group_id = static_cast<uint32_t>(item.get_group(0));
  const uint32_t wg_size = static_cast<uint32_t>(params.wg_size);

  const uint32_t ch_tile_idx = group_id % params.num_channel_tiles;
  const uint32_t rem_group = group_id / params.num_channel_tiles;
  const uint32_t row_tile_idx = rem_group % params.num_row_tiles;
  const uint32_t batch_idx = rem_group / params.num_row_tiles;

  const uint32_t ch_start = ch_tile_idx * params.channels_per_tile;
  const uint32_t valid_ch = std::min<uint32_t>(
      static_cast<uint32_t>(params.channels_per_tile),
      static_cast<uint32_t>(params.channels) - ch_start);
  const uint32_t row_start = row_tile_idx * params.rows_per_tile;
  const uint32_t valid_rows = std::min<uint32_t>(
      static_cast<uint32_t>(params.rows_per_tile),
      static_cast<uint32_t>(params.out_height) - row_start);
  const bool is_last_row_tile =
      row_tile_idx + 1u == static_cast<uint32_t>(params.num_row_tiles);
  const bool is_last_ch_tile =
      ch_tile_idx + 1u == static_cast<uint32_t>(params.num_channel_tiles);
  const uint32_t out_vecs_per_ch = static_cast<uint32_t>(
      is_last_row_tile ? params.tail_out_vecs : params.full_out_vecs);
  const col2im_detail::U32Divider div_out_vecs =
      is_last_row_tile ? params.div_tail_out_vecs : params.div_full_out_vecs;
  const uint32_t out_w = static_cast<uint32_t>(params.out_width);

  auto* slm_raw = static_cast<col2im_detail::Vec16B*>(
      syclexp::get_work_group_scratch_memory());
  col2im_detail::Vec16B* RESTRICT slm_tile =
      sycl::address_space_cast<
          sycl::access::address_space::local_space,
          sycl::access::decorated::no>(slm_raw)
          .get();

  uint32_t slm_base_elem = 0;
  uint32_t col_h_base = 0;
  col2im_detail::load_tile_to_slm<T>(
      params,
      local_id,
      batch_idx,
      ch_start,
      valid_ch,
      row_start,
      valid_rows,
      is_last_ch_tile,
      slm_tile,
      slm_base_elem,
      col_h_base);
  sycl::group_barrier(item.get_group());

  const T* RESTRICT slm_elems = reinterpret_cast<const T*>(slm_tile);
  const uint32_t total_out_vecs = valid_ch * out_vecs_per_ch;
  const uint32_t row_start_vec = (row_start * out_w) / kVecElems;
  OutVec* RESTRICT out_vecs = reinterpret_cast<OutVec*>(params.out_ptr);

  for (uint32_t vec_idx = local_id; vec_idx < total_out_vecs;
       vec_idx += wg_size) {
    const auto ch_divmod = div_out_vecs.divmod(vec_idx);
    const uint32_t ch_local = ch_divmod.div;
    const uint32_t ch_vec = ch_divmod.mod;
    const auto pixel_divmod = params.div_out_width.divmod(ch_vec * kVecElems);
    uint32_t row_rel = pixel_divmod.div;
    uint32_t col_idx = pixel_divmod.mod;
    const uint32_t ch_slm_base =
        slm_base_elem + ch_local * static_cast<uint32_t>(params.slm_ch_stride);

    OutVec out_vec;
#pragma unroll
    for (int j = 0; j < kVecElems; ++j) {
      const uint32_t h_im =
          row_start + row_rel + static_cast<uint32_t>(params.pad_h);
      const uint32_t w_im = col_idx + static_cast<uint32_t>(params.pad_w);
      const uint32_t h_col_start =
          (h_im < static_cast<uint32_t>(params.kernel_h))
          ? 0u
          : params.div_stride_h.div(
                h_im - static_cast<uint32_t>(params.kernel_h)) +
              1u;
      const uint32_t h_col_end = std::min<uint32_t>(
          params.div_stride_h.div(h_im) + 1u,
          static_cast<uint32_t>(params.col_height));
      const uint32_t w_col_start =
          (w_im < static_cast<uint32_t>(params.kernel_w))
          ? 0u
          : params.div_stride_w.div(
                w_im - static_cast<uint32_t>(params.kernel_w)) +
              1u;
      const uint32_t w_col_end = std::min<uint32_t>(
          params.div_stride_w.div(w_im) + 1u,
          static_cast<uint32_t>(params.col_width));

      using opmath_t = at::opmath_type<T>;
      opmath_t acc = static_cast<opmath_t>(0);
      for (uint32_t col_h = h_col_start; col_h < h_col_end; ++col_h) {
        const uint32_t kh = h_im - col_h * params.stride_h;
        const uint32_t row_off = ch_slm_base + kh * params.slm_kh_stride +
            (col_h - col_h_base) * params.slm_oh_stride;
        for (uint32_t col_w = w_col_start; col_w < w_col_end; ++col_w) {
          const uint32_t kw = w_im - col_w * params.stride_w;
          const uint32_t col_off =
              kw * params.slm_kw_stride + col_w * params.slm_ow_stride;
          acc += static_cast<opmath_t>(slm_elems[row_off + col_off]);
        }
      }
      out_vec[j] = static_cast<T>(acc);
      ++col_idx;
      if (col_idx == out_w) {
        col_idx = 0;
        ++row_rel;
      }
    }

    const size_t out_vec_idx =
        static_cast<size_t>(batch_idx * params.channels + ch_start + ch_local) *
            params.out_vecs_per_ch +
        row_start_vec + ch_vec;
    out_vecs[out_vec_idx] = out_vec;
  }
}

namespace {

template <auto* KernelFn>
inline int64_t cached_kernel_max_wg_size(at::DeviceIndex dev_id) {
  static thread_local std::pair<at::DeviceIndex, int64_t> cached{-1, 0};
  if (C10_LIKELY(cached.first == dev_id && cached.second > 0)) {
    return cached.second;
  }
  const int64_t max_wg = static_cast<int64_t>(
      at::xpu::getKernelMaxWorkGroupSize<KernelFn>(dev_id));
  cached = {dev_id, max_wg};
  return max_wg;
}

template <typename T>
bool launch_col2im_tiled_dynamic(
    const col2im_detail::Col2ImTileParams& params,
    int64_t num_tasks) {
  constexpr auto kfn = col2im_tiled_dynamic_kernel_impl<T>;
  const auto stream = at::xpu::getCurrentXPUStream();
  if (cached_kernel_max_wg_size<kfn>(stream.device_index()) < params.wg_size) {
    return false;
  }
  const size_t slm_bytes =
      static_cast<size_t>(col2im_detail::compute_tile_slm_bytes(
          params.slm_tile_vecs, params.out_width, params.rows_per_tile, 0, 0));
  sycl_kernel_submit<kfn>(
      num_tasks * params.wg_size, params.wg_size, stream, slm_bytes, params);
  return true;
}

template <typename T, int kMaxCoverH, int kMaxCoverW>
bool launch_col2im_tiled(
    const col2im_detail::Col2ImTileParams& params,
    int64_t num_tasks) {
  constexpr auto kfn = col2im_tiled_kernel_impl<T, kMaxCoverH, kMaxCoverW>;
  const auto stream = at::xpu::getCurrentXPUStream();
  if (cached_kernel_max_wg_size<kfn>(stream.device_index()) < params.wg_size) {
    return false;
  }
  const size_t slm_bytes =
      static_cast<size_t>(col2im_detail::compute_tile_slm_bytes(
          params.slm_tile_vecs,
          params.out_width,
          params.rows_per_tile,
          kMaxCoverH,
          kMaxCoverW));
  sycl_kernel_submit<kfn>(
      num_tasks * params.wg_size, params.wg_size, stream, slm_bytes, params);
  return true;
}

template <typename T>
int64_t get_col2im_tiled_max_wg_size_for_dtype(
    int cover_class,
    at::DeviceIndex dev_id) {
  switch (cover_class) {
    case 0:
      return cached_kernel_max_wg_size<col2im_tiled_kernel_impl<T, 1, 1>>(
          dev_id);
    case 1:
      return cached_kernel_max_wg_size<col2im_tiled_kernel_impl<T, 2, 2>>(
          dev_id);
    case 2:
      return cached_kernel_max_wg_size<col2im_tiled_kernel_impl<T, 9, 1>>(
          dev_id);
    case 3:
      return cached_kernel_max_wg_size<col2im_tiled_kernel_impl<T, 4, 4>>(
          dev_id);
    default:
      return cached_kernel_max_wg_size<col2im_tiled_dynamic_kernel_impl<T>>(
          dev_id);
  }
}

int64_t get_col2im_tiled_max_wg_size(
    at::ScalarType dtype,
    int cover_class,
    at::DeviceIndex dev_id) {
  if (dtype == at::kHalf) {
    return get_col2im_tiled_max_wg_size_for_dtype<c10::Half>(
        cover_class, dev_id);
  }
  if (dtype == at::kBFloat16) {
    return get_col2im_tiled_max_wg_size_for_dtype<c10::BFloat16>(
        cover_class, dev_id);
  }
  return get_col2im_tiled_max_wg_size_for_dtype<float>(cover_class, dev_id);
}

template <typename T>
bool dispatch_col2im_tiled_class(
    int cover_class,
    const col2im_detail::Col2ImTileParams& params,
    int64_t num_tasks) {
  switch (cover_class) {
    case 0:
      return launch_col2im_tiled<T, 1, 1>(params, num_tasks);
    case 1:
      return launch_col2im_tiled<T, 2, 2>(params, num_tasks);
    case 2:
      return launch_col2im_tiled<T, 9, 1>(params, num_tasks);
    default:
      return launch_col2im_tiled<T, 4, 4>(params, num_tasks);
  }
}

struct ValidatedCol2ImShape {
  int64_t batch_size = 0;
  int64_t col_channels = 0;
  int64_t num_blocks = 0;
  int64_t kernel_area = 0;
  int64_t channels = 0;
  int64_t col_height = 0;
  int64_t col_width = 0;
  int elem_bytes = 0;
  bool is_permuted = false;
};

bool validate_fast_path_inputs(
    const Tensor& input,
    const Tensor& output,
    int64_t out_height,
    int64_t out_width,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t stride_h,
    int64_t stride_w,
    ValidatedCol2ImShape& shape) {
  TORCH_INTERNAL_ASSERT(!output.is_alias_of(input));
  if (dilation_h != 1 || dilation_w != 1 || input.dim() != 3) {
    return false;
  }
  const auto dtype = input.scalar_type();
  if (dtype != at::kHalf && dtype != at::kBFloat16 && dtype != at::kFloat) {
    return false;
  }
  if (output.scalar_type() != dtype || !output.is_contiguous()) {
    return false;
  }

  constexpr int64_t kMaxInt = (int64_t(1) << 30) - 1;
  if (out_height <= 0 || out_width <= 0 || kernel_h <= 0 || kernel_w <= 0 ||
      stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0 ||
      out_height > kMaxInt || out_width > kMaxInt || kernel_h > kMaxInt ||
      kernel_w > kMaxInt || stride_h > kMaxInt || stride_w > kMaxInt ||
      pad_h > kMaxInt || pad_w > kMaxInt) {
    return false;
  }
  if (out_height + 2 * pad_h > kMaxInt || out_width + 2 * pad_w > kMaxInt ||
      out_height + pad_h + stride_h > kMaxInt ||
      out_width + pad_w + stride_w > kMaxInt) {
    return false;
  }
  if (kernel_h > kMaxInt / kernel_w || out_height > kMaxInt / out_width) {
    return false;
  }

  shape.batch_size = input.size(0);
  shape.col_channels = input.size(1);
  shape.num_blocks = input.size(2);
  shape.kernel_area = kernel_h * kernel_w;
  if (shape.batch_size <= 0 || shape.col_channels <= 0 ||
      shape.num_blocks <= 0 || shape.kernel_area <= 0 ||
      shape.batch_size > kMaxInt || shape.col_channels > kMaxInt ||
      shape.num_blocks > kMaxInt ||
      shape.col_channels % shape.kernel_area != 0) {
    return false;
  }
  shape.channels = shape.col_channels / shape.kernel_area;
  shape.col_height =
      (out_height + 2 * pad_h - (kernel_h - 1) - 1) / stride_h + 1;
  shape.col_width = (out_width + 2 * pad_w - (kernel_w - 1) - 1) / stride_w + 1;
  if (shape.col_height <= 0 || shape.col_width <= 0 ||
      shape.col_height > kMaxInt || shape.col_width > kMaxInt ||
      shape.col_height * shape.col_width != shape.num_blocks) {
    return false;
  }
  if (output.numel() !=
          shape.batch_size * shape.channels * out_height * out_width ||
      input.numel() >= (int64_t(1) << 31) ||
      output.numel() >= (int64_t(1) << 31)) {
    return false;
  }

  shape.elem_bytes = static_cast<int>(input.element_size());
  const int vec_elems = col2im_detail::kVecBytes / shape.elem_bytes;
  if ((out_height * out_width) % vec_elems != 0 ||
      reinterpret_cast<uintptr_t>(output.data_ptr()) %
              col2im_detail::kVecBytes !=
          0) {
    return false;
  }
  if (input.is_contiguous()) {
    if (reinterpret_cast<uintptr_t>(input.const_data_ptr()) %
                col2im_detail::kVecBytes !=
            0 ||
        input.numel() % vec_elems != 0) {
      return false;
    }
    shape.is_permuted = false;
    return true;
  }
  if (input.transpose(1, 2).is_contiguous()) {
    if ((shape.col_channels * shape.elem_bytes) % col2im_detail::kVecBytes !=
            0 ||
        reinterpret_cast<uintptr_t>(input.const_data_ptr()) %
                col2im_detail::kVecBytes !=
            0) {
      return false;
    }
    shape.is_permuted = true;
    return true;
  }
  return false;
}

bool select_cover_class(
    int64_t kernel_h,
    int64_t stride_h,
    int64_t kernel_w,
    int64_t stride_w,
    int& cover_class,
    int& max_cover_h,
    int& max_cover_w) {
  const int max_cover_h_req = static_cast<int>((kernel_h - 1) / stride_h + 1);
  const int max_cover_w_req = static_cast<int>((kernel_w - 1) / stride_w + 1);
  if (max_cover_h_req <= 1 && max_cover_w_req <= 1) {
    cover_class = 0;
    max_cover_h = 1;
    max_cover_w = 1;
  } else if (max_cover_h_req <= 2 && max_cover_w_req <= 2) {
    cover_class = 1;
    max_cover_h = 2;
    max_cover_w = 2;
  } else if (max_cover_h_req <= 9 && max_cover_w_req <= 1) {
    cover_class = 2;
    max_cover_h = 9;
    max_cover_w = 1;
  } else if (max_cover_h_req <= 4 && max_cover_w_req <= 4) {
    cover_class = 3;
    max_cover_h = 4;
    max_cover_w = 4;
  } else {
    return false;
  }
  return true;
}

const col2im_detail::TilePlan& get_or_create_tile_plan(
    const ValidatedCol2ImShape& shape,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t stride_h,
    int64_t pad_h,
    int64_t out_height,
    int64_t out_width,
    int max_cover_h,
    int max_cover_w,
    int64_t dev_slm_bytes,
    int64_t num_xe_cores,
    int64_t slots_per_core,
    int max_wg_cand) {
  using PlanKey = std::array<int64_t, 18>;
  static thread_local std::map<PlanKey, col2im_detail::TilePlan> plan_cache;
  const PlanKey key{
      shape.is_permuted ? 1 : 0,
      shape.batch_size,
      shape.channels,
      kernel_h,
      kernel_w,
      stride_h,
      pad_h,
      out_height,
      out_width,
      shape.col_height,
      shape.col_width,
      shape.elem_bytes,
      max_cover_h,
      max_cover_w,
      dev_slm_bytes,
      num_xe_cores,
      slots_per_core,
      max_wg_cand};
  auto it = plan_cache.find(key);
  if (it == plan_cache.end()) {
    if (plan_cache.size() >= col2im_detail::kPlanCacheLimit) {
      plan_cache.clear();
    }
    it = plan_cache
             .emplace(
                 key,
                 col2im_detail::make_tile_plan(
                     shape.is_permuted,
                     static_cast<int>(shape.batch_size),
                     static_cast<int>(shape.channels),
                     static_cast<int>(kernel_h),
                     static_cast<int>(kernel_w),
                     static_cast<int>(stride_h),
                     static_cast<int>(pad_h),
                     static_cast<int>(out_height),
                     static_cast<int>(out_width),
                     static_cast<int>(shape.col_height),
                     static_cast<int>(shape.col_width),
                     shape.elem_bytes,
                     max_cover_h,
                     max_cover_w,
                     dev_slm_bytes,
                     num_xe_cores,
                     slots_per_core,
                     max_wg_cand))
             .first;
  }
  return it->second;
}

col2im_detail::Col2ImTileParams build_tile_params(
    const Tensor& input,
    const Tensor& output,
    const ValidatedCol2ImShape& shape,
    const col2im_detail::TilePlan& plan,
    int64_t out_height,
    int64_t out_width,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t stride_h,
    int64_t stride_w) {
  using col2im_detail::ceil_div;
  using col2im_detail::kVecBytes;
  using col2im_detail::U32Divider;
  const int vec_elems = kVecBytes / shape.elem_bytes;

  col2im_detail::Col2ImTileParams params{};
  params.in_ptr = static_cast<const char*>(input.const_data_ptr());
  params.out_ptr = static_cast<char*>(output.data_ptr());
  params.batch_size = static_cast<int>(shape.batch_size);
  params.channels = static_cast<int>(shape.channels);
  params.out_height = static_cast<int>(out_height);
  params.out_width = static_cast<int>(out_width);
  params.col_height = static_cast<int>(shape.col_height);
  params.col_width = static_cast<int>(shape.col_width);
  params.kernel_h = static_cast<int>(kernel_h);
  params.kernel_w = static_cast<int>(kernel_w);
  params.stride_h = static_cast<int>(stride_h);
  params.stride_w = static_cast<int>(stride_w);
  params.pad_h = static_cast<int>(pad_h);
  params.pad_w = static_cast<int>(pad_w);
  params.num_blocks = static_cast<int>(shape.num_blocks);
  params.kernel_area = static_cast<int>(shape.kernel_area);
  params.col_channels = static_cast<int>(shape.col_channels);
  params.is_permuted = shape.is_permuted ? 1 : 0;
  params.channels_per_tile = plan.channels_per_tile;
  params.rows_per_tile = plan.rows_per_tile;
  params.num_channel_tiles = plan.num_channel_tiles;
  params.num_row_tiles = plan.num_row_tiles;
  params.wg_size = plan.wg_size;
  params.slm_tile_vecs = plan.slm_tile_vecs;

  if (shape.is_permuted) {
    params.slm_row_vecs = static_cast<int>(
        static_cast<int64_t>(plan.channels_per_tile) * shape.kernel_area *
        shape.elem_bytes / kVecBytes);
    params.global_row_vecs =
        static_cast<int>(shape.col_channels * shape.elem_bytes / kVecBytes);
    const int slm_row_elems = params.slm_row_vecs * vec_elems;
    params.slm_kh_stride = static_cast<int>(kernel_w);
    params.slm_kw_stride = 1;
    params.slm_oh_stride = static_cast<int>(shape.col_width) * slm_row_elems;
    params.slm_ow_stride = slm_row_elems;
    params.slm_ch_stride = static_cast<int>(shape.kernel_area);
  } else {
    params.slm_row_vecs = 1;
    params.global_row_vecs = 1;
    params.slm_kh_stride = static_cast<int>(kernel_w * shape.num_blocks);
    params.slm_kw_stride = static_cast<int>(shape.num_blocks);
    params.slm_oh_stride = static_cast<int>(shape.col_width);
    params.slm_ow_stride = 1;
    params.slm_ch_stride =
        static_cast<int>(shape.kernel_area * shape.num_blocks);
  }

  const int tail_ch = static_cast<int>(shape.channels) -
      (plan.num_channel_tiles - 1) * plan.channels_per_tile;
  const int tail_rows = static_cast<int>(out_height) -
      (plan.num_row_tiles - 1) * plan.rows_per_tile;
  params.full_ch_vecs = static_cast<int>(ceil_div(
      static_cast<int64_t>(plan.channels_per_tile) * shape.kernel_area *
          shape.elem_bytes,
      kVecBytes));
  params.tail_ch_vecs = static_cast<int>(ceil_div(
      static_cast<int64_t>(tail_ch) * shape.kernel_area * shape.elem_bytes,
      kVecBytes));
  params.full_out_vecs = static_cast<int>(
      static_cast<int64_t>(plan.rows_per_tile) * out_width / vec_elems);
  params.tail_out_vecs =
      static_cast<int>(static_cast<int64_t>(tail_rows) * out_width / vec_elems);
  params.out_vecs_per_ch = static_cast<int>(out_height * out_width / vec_elems);

  params.div_out_width = U32Divider(static_cast<uint32_t>(out_width));
  params.div_stride_h = U32Divider(static_cast<uint32_t>(stride_h));
  params.div_stride_w = U32Divider(static_cast<uint32_t>(stride_w));
  params.div_full_out_vecs =
      U32Divider(static_cast<uint32_t>(params.full_out_vecs));
  params.div_tail_out_vecs =
      U32Divider(static_cast<uint32_t>(params.tail_out_vecs));
  params.div_full_ch_vecs =
      U32Divider(static_cast<uint32_t>(params.full_ch_vecs));
  params.div_tail_ch_vecs =
      U32Divider(static_cast<uint32_t>(params.tail_ch_vecs));
  return params;
}

bool try_col2im_fast_path(
    const Tensor& input,
    const Tensor& output,
    int64_t out_height,
    int64_t out_width,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t stride_h,
    int64_t stride_w) {
  ValidatedCol2ImShape shape;
  if (!validate_fast_path_inputs(
          input,
          output,
          out_height,
          out_width,
          kernel_h,
          kernel_w,
          dilation_h,
          dilation_w,
          pad_h,
          pad_w,
          stride_h,
          stride_w,
          shape)) {
    return false;
  }

  const auto* dev_prop = at::xpu::getCurrentDeviceProperties();
  const auto& sg_sizes = dev_prop->sub_group_sizes;
  if (std::find(
          sg_sizes.begin(), sg_sizes.end(), col2im_detail::kSubgroupSize) ==
      sg_sizes.end()) {
    return false;
  }

  const int64_t dev_slm_bytes =
      static_cast<int64_t>(at::xpu::getDeviceLocalMemSize());
  const int64_t num_xe_cores = std::max<int64_t>(
      1, static_cast<int64_t>(at::xpu::getDeviceXeCoreCount()));
  const int64_t eu_per_xc = std::max<int64_t>(
      1, static_cast<int64_t>(at::xpu::getDeviceEUCountPerXeCore()));
  const int64_t slots_per_core = std::max<int64_t>(
      1, eu_per_xc * static_cast<int64_t>(dev_prop->gpu_hw_threads_per_eu));
  const auto stream = at::xpu::getCurrentXPUStream();
  const int64_t dev_max_wg =
      static_cast<int64_t>(at::xpu::getDeviceMaxWorkGroupSize());
  const int64_t xve_wg_cap = eu_per_xc * col2im_detail::kSubgroupSize;

  int cover_class = -1;
  int max_cover_h = 0;
  int max_cover_w = 0;
  const bool has_cover_class = select_cover_class(
      kernel_h,
      stride_h,
      kernel_w,
      stride_w,
      cover_class,
      max_cover_h,
      max_cover_w);

  col2im_detail::TilePlan plan;
  bool use_table_kernel = false;
  if (has_cover_class) {
    const int64_t kernel_max_wg = get_col2im_tiled_max_wg_size(
        input.scalar_type(), cover_class, stream.device_index());
    // Cap candidate work-group size at one subgroup per XVE of an Xe-core and
    // at the compiled kernel's max work-group size.
    const int max_wg_cand =
        (static_cast<int>(
             std::min(xve_wg_cap, std::min(dev_max_wg, kernel_max_wg))) /
         col2im_detail::kSubgroupSize) *
        col2im_detail::kSubgroupSize;
    plan = get_or_create_tile_plan(
        shape,
        kernel_h,
        kernel_w,
        stride_h,
        pad_h,
        out_height,
        out_width,
        max_cover_h,
        max_cover_w,
        dev_slm_bytes,
        num_xe_cores,
        slots_per_core,
        max_wg_cand);
    use_table_kernel = plan.valid;
  }
  if (!use_table_kernel) {
    max_cover_h = 0;
    max_cover_w = 0;
    const int64_t kernel_max_wg = get_col2im_tiled_max_wg_size(
        input.scalar_type(), /*cover_class=*/-1, stream.device_index());
    const int max_wg_cand =
        (static_cast<int>(
             std::min(xve_wg_cap, std::min(dev_max_wg, kernel_max_wg))) /
         col2im_detail::kSubgroupSize) *
        col2im_detail::kSubgroupSize;
    plan = get_or_create_tile_plan(
        shape,
        kernel_h,
        kernel_w,
        stride_h,
        pad_h,
        out_height,
        out_width,
        0,
        0,
        dev_slm_bytes,
        num_xe_cores,
        slots_per_core,
        max_wg_cand);
  }
  if (!plan.valid) {
    return false;
  }

  const int64_t tile_slm_bytes = col2im_detail::compute_tile_slm_bytes(
      plan.slm_tile_vecs,
      out_width,
      plan.rows_per_tile,
      max_cover_h,
      max_cover_w);
  const int64_t num_tasks =
      shape.batch_size * plan.num_channel_tiles * plan.num_row_tiles;
  if (num_tasks >= (int64_t(1) << 31) || tile_slm_bytes > dev_slm_bytes) {
    return false;
  }

  const col2im_detail::Col2ImTileParams params = build_tile_params(
      input,
      output,
      shape,
      plan,
      out_height,
      out_width,
      kernel_h,
      kernel_w,
      pad_h,
      pad_w,
      stride_h,
      stride_w);

  const auto dtype = input.scalar_type();
  if (!use_table_kernel) {
    if (dtype == at::kHalf) {
      return launch_col2im_tiled_dynamic<c10::Half>(params, num_tasks);
    }
    if (dtype == at::kBFloat16) {
      return launch_col2im_tiled_dynamic<c10::BFloat16>(params, num_tasks);
    }
    return launch_col2im_tiled_dynamic<float>(params, num_tasks);
  }
  if (dtype == at::kHalf) {
    return dispatch_col2im_tiled_class<c10::Half>(
        cover_class, params, num_tasks);
  }
  if (dtype == at::kBFloat16) {
    return dispatch_col2im_tiled_class<c10::BFloat16>(
        cover_class, params, num_tasks);
  }
  return dispatch_col2im_tiled_class<float>(cover_class, params, num_tasks);
}

} // namespace

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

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

  // Try fast path (single launch, SLM-staged tiles, 16-byte aligned stores).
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

        col2im_ff_launch<scalar_t>(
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
            is_permuted,
            output.data_ptr<scalar_t>());

        if (!batched_input) {
          output.resize_({n_output_plane, output_height, output_width});
        }
      });
}

} // namespace at::native::xpu
