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
#include <comm/xpu_aten.h>

#include <ATen/native/im2col_shape_check.h>
#include <ATen/xpu/XPUContext.h>
#include <comm/Runtime.h>
#include <comm/SYCLContext.h>
#include <comm/SYCLHelpers.h>

#include <ATen/native/xpu/sycl/Col2ImKernel.h>
#include <ATen/native/xpu/sycl/IntegerDivider.h>
#include <ATen/native/xpu/sycl/MemoryAccessUtils.h>

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <numeric>
#include <vector>

namespace at::native::xpu {

// ---------------------------------------------------------------------------
// General per-image fallback kernel (one work-item per output pixel)
// ---------------------------------------------------------------------------

template <typename T>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void col2im_ff_kernel(
    const T* in_data,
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
    T* out_data) {
  auto itemId = syclext::this_work_item::get_nd_item<1>();
  auto in_ptr = in_data;
  auto out_ptr = out_data;
  auto id = itemId.get_global_id(0);
  if (id >= channels * height * width) {
    return;
  }

  T val = static_cast<T>(0);
  const int64_t w_im = id % width + pad_w;
  const int64_t h_im = (id / width) % height + pad_h;
  const int64_t c_im = id / (width * height);
  int64_t kernel_extent_w = (kernel_w - 1) * dilation_w + 1;
  int64_t kernel_extent_h = (kernel_h - 1) * dilation_h + 1;
  // compute the start and end of the output
  const int64_t w_col_start =
      (w_im < kernel_extent_w) ? 0 : (w_im - kernel_extent_w) / stride_w + 1;
  const int64_t w_col_end = std::min(w_im / stride_w + 1, output_width);
  const int64_t h_col_start =
      (h_im < kernel_extent_h) ? 0 : (h_im - kernel_extent_h) / stride_h + 1;
  const int64_t h_col_end = std::min(h_im / stride_h + 1, output_height);

  for (int64_t h_col = h_col_start; h_col < h_col_end; h_col += 1) {
    for (int64_t w_col = w_col_start; w_col < w_col_end; w_col += 1) {
      int64_t h_k = (h_im - h_col * stride_h);
      int64_t w_k = (w_im - w_col * stride_w);
      if (h_k % dilation_h == 0 && w_k % dilation_w == 0) {
        h_k /= dilation_h;
        w_k /= dilation_w;
        int64_t data_col_index =
            (((c_im * kernel_h + h_k) * kernel_w + w_k) * output_height +
             h_col) *
                output_width +
            w_col;
        val += in_ptr[data_col_index];
      }
    }
  }
  out_ptr[id] = static_cast<T>(val);
}

template <typename T>
static void col2im_per_image_launch(
    const T* data_col,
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
  auto& sycl_queue = at::xpu::getCurrentSYCLQueue();
  auto total_threads = channels * width * height;
  int64_t local_range =
      at::xpu::getKernelMaxWorkGroupSize<col2im_ff_kernel<T>>();
  int64_t global_range =
      ((total_threads + local_range - 1) / local_range) * local_range;
  sycl_kernel_submit<col2im_ff_kernel<T>>(
      ::sycl::range<1>(global_range),
      ::sycl::range<1>(local_range),
      sycl_queue,
      0,
      data_col,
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

// ---------------------------------------------------------------------------
// Fast path: single-launch SLM-staged tiles with 16-byte aligned output stores
// ---------------------------------------------------------------------------

namespace col2im_detail {

using Vec16B = memory::aligned_vector<uint32_t, 4>;
using U32Divider = at::detail::IntDivider<uint32_t>;

// Sentinel offset for out-of-bounds window entries; clamped to zero slot.
constexpr uint32_t kInvalidOffset = 1u << 28;
constexpr int kLoadUnroll = 4;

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
    Vec16B* slm_tile,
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
        (reinterpret_cast<uintptr_t>(params.in_ptr) + byte_offset) & 15u;
    const auto* src_vecs = reinterpret_cast<const Vec16B*>(
        params.in_ptr + (byte_offset - misalign));
    slm_base_elem = misalign / kElemBytes;
    const uint32_t total_vecs =
        (misalign +
         valid_ch * params.kernel_area * params.num_blocks * kElemBytes +
         15u) >>
        4;
    for (uint32_t base = local_id; base < total_vecs;
         base += wg_size * kLoadUnroll) {
      Vec16B loaded[kLoadUnroll];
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
    const uint32_t col_h_hi = sycl::min<uint32_t>(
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
    const auto* src_vecs = reinterpret_cast<const Vec16B*>(params.in_ptr);
    const size_t ch_vec_start =
        (static_cast<size_t>(ch_start) * params.kernel_area * kElemBytes) >> 4;

    for (uint32_t base = local_id; base < total_vecs;
         base += wg_size * kLoadUnroll) {
      Vec16B loaded[kLoadUnroll];
#pragma unroll
      for (int u = 0; u < kLoadUnroll; ++u) {
        const uint32_t idx = base + u * wg_size;
        if (idx < total_vecs) {
          const auto dm = div_ch_vecs.divmod(idx);
          const size_t global_row =
              static_cast<size_t>(batch_idx) * params.num_blocks + first_block +
              dm.div;
          loaded[u] = src_vecs
              [global_row * params.global_row_vecs + ch_vec_start + dm.mod];
        }
      }
#pragma unroll
      for (int u = 0; u < kLoadUnroll; ++u) {
        const uint32_t idx = base + u * wg_size;
        if (idx < total_vecs) {
          const auto dm = div_ch_vecs.divmod(idx);
          slm_tile[dm.div * params.slm_row_vecs + dm.mod] = loaded[u];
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
    int* slm_table) {
  const uint32_t wg_size = static_cast<uint32_t>(params.wg_size);
  const uint32_t out_w = static_cast<uint32_t>(params.out_width);

  // Column-axis offset table: [out_width * kMaxCoverW]
  for (uint32_t e = local_id; e < out_w * kMaxCoverW; e += wg_size) {
    const uint32_t w = e / kMaxCoverW;
    const uint32_t w_cover = e - w * kMaxCoverW;
    const uint32_t wp = w + static_cast<uint32_t>(params.pad_w);
    const auto dm = params.div_stride_w.divmod(wp);
    const int col_w = static_cast<int>(dm.div) - static_cast<int>(w_cover);
    const uint32_t kw =
        dm.mod + w_cover * static_cast<uint32_t>(params.stride_w);
    const bool valid = static_cast<uint32_t>(col_w) <
            static_cast<uint32_t>(params.col_width) &&
        kw < static_cast<uint32_t>(params.kernel_w);
    slm_table[e] = valid
        ? static_cast<int>(
              kw * params.slm_kw_stride +
              static_cast<uint32_t>(col_w) * params.slm_ow_stride)
        : static_cast<int>(kInvalidOffset);
  }

  // Row-axis offset table: [valid_rows * kMaxCoverH]
  for (uint32_t e = local_id; e < valid_rows * kMaxCoverH; e += wg_size) {
    const uint32_t r = e / kMaxCoverH;
    const uint32_t h_cover = e - r * kMaxCoverH;
    const uint32_t hp = row_start + r + static_cast<uint32_t>(params.pad_h);
    const auto dm = params.div_stride_h.divmod(hp);
    const int col_h = static_cast<int>(dm.div) - static_cast<int>(h_cover);
    const uint32_t kh =
        dm.mod + h_cover * static_cast<uint32_t>(params.stride_h);
    const bool valid = static_cast<uint32_t>(col_h) <
            static_cast<uint32_t>(params.col_height) &&
        kh < static_cast<uint32_t>(params.kernel_h);
    slm_table[out_w * kMaxCoverW + e] = valid
        ? static_cast<int>(
              kh * params.slm_kh_stride +
              (static_cast<uint32_t>(col_h) - col_h_base) *
                  params.slm_oh_stride)
        : static_cast<int>(kInvalidOffset);
  }
}

// 1-D permuted unit-stride fold parameters (kKernelH in {3, 5, 7, 9}).
// Each work-group folds 16 channels x kCol1DRows output rows; every 8 SLM rows
// carry a 16-byte skew to avoid SLM bank conflicts.
constexpr int kCol1DRows = 64;
constexpr int kCol1DChannelsPerWG = 16;
constexpr int kCol1DWGSize = 2 * kCol1DRows;

struct Col2Im1DPermutedParams {
  const Vec16B* in_ptr;
  char* out_ptr;
  int channels;
  int out_height;
  int col_height;
  int pad_h;
  int num_blocks;
  int global_row_vecs;
  int num_channel_tiles;
  int num_row_tiles;
};

template <typename T, int kKernelH, int kParity>
inline void gather_1d_paired(
    memory::aligned_vector<T, 8>& out_vec,
    const uint32_t* slm_u32,
    uint32_t base_u32) {
  constexpr int kRowVecs = 2 * kKernelH;
  constexpr int kRowU32 = (kRowVecs * 8) / 2;
  constexpr int kSkewU32 = 4; // 16-byte skew every 8 rows
#pragma unroll
  for (int r = 0; r < kKernelH + 7; ++r) {
    const int kh_lo = sycl::max(0, kKernelH - 1 - r);
    const int kh_hi = sycl::min(kKernelH - 1, kKernelH + 6 - r);
    const int word_lo = (kh_lo + kParity) >> 1;
    const int word_hi = (kh_hi + kParity) >> 1;
    uint32_t words[(kKernelH + 3) / 2];
#pragma unroll
    for (int q = word_lo; q <= word_hi; ++q) {
      words[q - word_lo] =
          slm_u32[base_u32 + r * kRowU32 + (r >> 3) * kSkewU32 + q];
    }
#pragma unroll
    for (int kh = kh_hi; kh >= kh_lo; --kh) {
      const int q = (kh + kParity) >> 1;
      const int half_idx = (kh + kParity) & 1;
      out_vec[r - (kKernelH - 1) + kh] +=
          T(static_cast<uint16_t>(words[q - word_lo] >> (16 * half_idx)),
            T::from_bits());
    }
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
    if (count <= 64) {
      for (int v = step; v <= top_mult; v += step) {
        vals.push_back(v);
      }
    } else {
      for (int i = 1; i <= 32; ++i) {
        vals.push_back(i * step);
      }
      for (int v = 32 * step; v < top_mult;) {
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

// Select (channels_per_tile, rows_per_tile, wg_size) balancing halo overlap,
// work-item tail efficiency, and SLM-constrained occupancy on the active GPU.
// Caps each WG to <= 3/16 of device local memory size (getDeviceLocalMemSize(),
// which matches per-Xe-core SLM on BMG/PVC: 24 KB on 128 KB devices; >128 KB
// scales proportionally, e.g. 48 KB on 256 KB, and has not been hardware-tuned)
// while keeping at least 24 KB (clamped to dev_slm_bytes) on 64 KB devices.
inline TilePlan make_tile_plan(
    bool is_permuted,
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
    int64_t slots_per_core) {
  const int64_t max_slm_bytes = std::min<int64_t>(
      dev_slm_bytes, std::max<int64_t>(24576, (dev_slm_bytes * 3) / 16));
  const int64_t max_tile_bytes = std::max<int64_t>(0, max_slm_bytes - 4096);
  if (max_tile_bytes < 256) {
    return TilePlan{};
  }

  const int kernel_area = kernel_h * kernel_w;
  const int num_blocks = col_height * col_width;
  const int vec_elems = 16 / elem_bytes;
  // Align contiguous channel tiles to whole 64-byte output cache lines.
  int ch_quantum = static_cast<int>(
      64 /
      std::gcd<int64_t>(
          64, static_cast<int64_t>(out_height) * out_width * elem_bytes));
  int row_quantum = out_height;
  if (is_permuted) {
    ch_quantum = static_cast<int>(
        16 /
        std::gcd<int64_t>(16, static_cast<int64_t>(kernel_area) * elem_bytes));
    row_quantum = vec_elems / std::gcd(vec_elems, out_width);
  }

  const int64_t unit_ch_bytes = is_permuted
      ? static_cast<int64_t>(col_width) * kernel_area * elem_bytes
      : static_cast<int64_t>(kernel_area) * num_blocks * elem_bytes;
  const int64_t ch_budget =
      is_permuted ? max_tile_bytes : (max_tile_bytes - 16);
  if (unit_ch_bytes <= 0 || ch_budget <= 0) {
    return TilePlan{};
  }
  const int max_ch =
      static_cast<int>(std::min<int64_t>(channels, ch_budget / unit_ch_bytes));
  if (max_ch < 1) {
    return TilePlan{};
  }
  const int64_t max_rows_for_table =
      ((max_slm_bytes - 16) / 4 -
       static_cast<int64_t>(out_width) * max_cover_w) /
      std::max(1, max_cover_h);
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
            static_cast<int64_t>(channels) * kernel_area * elem_bytes, 256)
      : unit_ch_bytes;
  const int64_t dev_slm_kb = std::max<int64_t>(1, dev_slm_bytes / 1024);
  const double target_active_sgs =
      static_cast<double>(std::max<int64_t>(1, slots_per_core / 4));

  struct PlanCandidate {
    double cost;
    int wg_size;
    int ch_tile;
    int row_tile;
    int64_t tile_bytes;
  };
  std::vector<PlanCandidate> candidates;

  for (int row_tile : row_cands) {
    const int num_row_tiles = static_cast<int>(ceil_div(out_height, row_tile));
    if (num_row_tiles > 4096) {
      continue;
    }
    int max_in_rows = 1;
    int64_t total_in_blocks = 0;
    if (is_permuted) {
      max_in_rows = 0;
      for (int i = 0; i < num_row_tiles; ++i) {
        const int r = input_rows_for_slice(
            i * row_tile,
            std::min(out_height, (i + 1) * row_tile),
            kernel_h,
            stride_h,
            pad_h,
            col_height);
        max_in_rows = std::max(max_in_rows, r);
        total_in_blocks += r;
      }
      if (max_in_rows <= 0 ||
          static_cast<int64_t>(max_in_rows) * col_width * min_ch_bytes >
              max_tile_bytes) {
        continue;
      }
      total_in_blocks *= col_width;
    }

    for (int ch_tile : ch_cands) {
      if (is_permuted &&
          static_cast<int64_t>(ch_tile) * kernel_area * elem_bytes < 256 &&
          ch_tile < channels) {
        continue;
      }
      const int64_t tile_bytes = is_permuted
          ? static_cast<int64_t>(max_in_rows) * col_width * ch_tile *
              kernel_area * elem_bytes
          : static_cast<int64_t>(ch_tile) * kernel_area * num_blocks *
                  elem_bytes +
              16;
      if (tile_bytes > max_tile_bytes) {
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
      const int64_t tab_bytes = (static_cast<int64_t>(out_width) * max_cover_w +
                                 static_cast<int64_t>(row_tile) * max_cover_h) *
          4;
      const int64_t slm_bytes = tile_bytes + 16 + tab_bytes;
      if (slm_bytes > max_slm_bytes) {
        continue;
      }
      int64_t slm_class_kb = dev_slm_kb;
      for (int64_t c : {1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256}) {
        if (c * 1024 >= slm_bytes) {
          slm_class_kb = c;
          break;
        }
      }
      const int tail_ch = channels - (num_ch_tiles - 1) * ch_tile;
      const int tail_rows = out_height - (num_row_tiles - 1) * row_tile;
      for (int wg_size = 32; wg_size <= 256; wg_size += 32) {
        int64_t wi_iters = 0;
        const int ch_sizes[2] = {ch_tile, tail_ch};
        const int64_t ch_counts[2] = {num_ch_tiles - 1, 1};
        const int row_sizes[2] = {row_tile, tail_rows};
        const int64_t row_counts[2] = {num_row_tiles - 1, 1};
        for (int a = 0; a < 2; ++a) {
          for (int b = 0; b < 2; ++b) {
            const int64_t nv = static_cast<int64_t>(ch_sizes[a]) *
                row_sizes[b] * out_width / vec_elems;
            wi_iters +=
                ch_counts[a] * row_counts[b] * ceil_div(nv, wg_size) * wg_size;
          }
        }
        const double iter_overhead = static_cast<double>(wi_iters) /
            static_cast<double>(static_cast<int64_t>(channels) * out_height *
                                out_width / vec_elems);
        const int64_t max_wgs_slm =
            std::max<int64_t>(1, dev_slm_kb / slm_class_kb);
        const int64_t active_sgs =
            std::min(slots_per_core, max_wgs_slm * (wg_size / 32));
        const double occ_penalty =
            std::max(1.0, target_active_sgs / static_cast<double>(active_sgs));
        candidates.push_back(
            {halo_factor * iter_overhead * occ_penalty,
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
  for (const auto& c : candidates) {
    min_cost = std::min(min_cost, c.cost);
  }
  const PlanCandidate* best = nullptr;
  for (const auto& c : candidates) {
    if (c.cost > min_cost * 1.03) {
      continue;
    }
    if (!best || c.wg_size > best->wg_size ||
        (c.wg_size == best->wg_size && c.tile_bytes > best->tile_bytes)) {
      best = &c;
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
  if (is_permuted) {
    int max_in_rows = 0;
    for (int i = 0; i < plan.num_row_tiles; ++i) {
      max_in_rows = std::max(
          max_in_rows,
          input_rows_for_slice(
              i * plan.rows_per_tile,
              std::min(out_height, (i + 1) * plan.rows_per_tile),
              kernel_h,
              stride_h,
              pad_h,
              col_height));
    }
    plan.slm_tile_vecs = static_cast<int>(
        static_cast<int64_t>(max_in_rows) * col_width *
        (static_cast<int64_t>(plan.channels_per_tile) * kernel_area *
         elem_bytes / 16));
  } else {
    plan.slm_tile_vecs = static_cast<int>(
        (static_cast<int64_t>(plan.channels_per_tile) * kernel_area *
             num_blocks * elem_bytes +
         30) /
            16 +
        1);
  }
  if (plan.slm_tile_vecs < 1) {
    plan.slm_tile_vecs = 1;
  }
  return plan;
}

} // namespace col2im_detail

// Subgroup size 32 keeps 16-byte vector stores aligned across the 32
// work-items of a subgroup; validated optimal on Arc Pro B60 for tiled 2-D
// fold.
template <typename T, int kMaxCoverH, int kMaxCoverW>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<32>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void col2im_tiled_kernel_impl(col2im_detail::Col2ImTileParams params) {
  constexpr int kElemBytes = sizeof(T);
  constexpr int kVecElems = 16 / kElemBytes;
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
  const uint32_t valid_ch = sycl::min<uint32_t>(
      static_cast<uint32_t>(params.channels_per_tile),
      static_cast<uint32_t>(params.channels) - ch_start);
  const uint32_t row_start = row_tile_idx * params.rows_per_tile;
  const uint32_t valid_rows = sycl::min<uint32_t>(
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
  auto* slm_tile = sycl::address_space_cast<
                       sycl::access::address_space::local_space,
                       sycl::access::decorated::no>(slm_raw)
                       .get();
  int* slm_table =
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
  const auto* slm_elems = reinterpret_cast<const T*>(slm_tile);
  const uint32_t total_out_vecs = valid_ch * out_vecs_per_ch;
  const uint32_t row_start_vec = (row_start * out_w) / kVecElems;
  auto* out_vecs = reinterpret_cast<OutVec*>(params.out_ptr);

  for (uint32_t vec_idx = local_id; vec_idx < total_out_vecs;
       vec_idx += wg_size) {
    const auto ch_dm = div_out_vecs.divmod(vec_idx);
    const uint32_t ch_local = ch_dm.div;
    const uint32_t ch_vec = ch_dm.mod;
    const auto pix_dm = params.div_out_width.divmod(ch_vec * kVecElems);
    uint32_t row_rel = pix_dm.div;
    uint32_t col_idx = pix_dm.mod;
    const uint32_t ch_slm_base =
        slm_base_elem + ch_local * static_cast<uint32_t>(params.slm_ch_stride);

    OutVec out_vec;
#pragma unroll
    for (int j = 0; j < kVecElems; ++j) {
      uint32_t row_offs[kMaxCoverH];
      uint32_t col_offs[kMaxCoverW];
#pragma unroll
      for (int hh = 0; hh < kMaxCoverH; ++hh) {
        row_offs[hh] =
            static_cast<uint32_t>(
                slm_table[out_w * kMaxCoverW + row_rel * kMaxCoverH + hh]) +
            ch_slm_base;
      }
#pragma unroll
      for (int ww = 0; ww < kMaxCoverW; ++ww) {
        col_offs[ww] =
            static_cast<uint32_t>(slm_table[col_idx * kMaxCoverW + ww]);
      }
      T acc = static_cast<T>(0);
#pragma unroll
      for (int hh = kMaxCoverH - 1; hh >= 0; --hh) {
#pragma unroll
        for (int ww = kMaxCoverW - 1; ww >= 0; --ww) {
          // Valid SLM element offsets are strictly < zero_slot_elem <
          // kInvalidOffset (2^28), whereas any out-of-bounds row or column
          // entry adds kInvalidOffset; clamping to zero_slot_elem safely reads
          // the zero-filled sentinel vector without branching.
          const uint32_t idx =
              sycl::min(row_offs[hh] + col_offs[ww], zero_slot_elem);
          acc += slm_elems[idx];
        }
      }
      out_vec[j] = acc;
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

// Specialized 1-D permuted 16-bit unit-stride fold (kKernelH in {3, 5, 7, 9}).
// Subgroup size 16 maps each subgroup to 2 adjacent channels (even/odd parity
// across lanes 0..7 and 8..15), where each lane computes 8 consecutive output
// rows via paired 32-bit SLM reads; staging adds +1 vector skew per 8 rows
// (kSkewVecs) to avoid SLM bank conflicts across adjacent rows.
template <typename T, int kKernelH>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<16>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void col2im_1d_permuted_kernel_impl(
    col2im_detail::Col2Im1DPermutedParams params) {
  constexpr int kChPerWG = col2im_detail::kCol1DChannelsPerWG;
  constexpr int kRowsPerWG = col2im_detail::kCol1DRows;
  constexpr int kWGSize = col2im_detail::kCol1DWGSize;
  constexpr int kRowVecs = 2 * kKernelH;
  constexpr int kTileRows = kRowsPerWG + kKernelH - 1;
  constexpr int kNumLoadVecs = kTileRows * kRowVecs;
  constexpr int kLoadUnroll = (kNumLoadVecs + kWGSize - 1) / kWGSize;
  constexpr int kRowElems = kRowVecs * 8;
  constexpr int kSkewVecs = 1;
  constexpr int kSkewElems = kSkewVecs * 8;
  using OutVec = memory::aligned_vector<T, 8>;

  auto item = syclext::this_work_item::get_nd_item<1>();
  const uint32_t local_id = static_cast<uint32_t>(item.get_local_id(0));
  const uint32_t group_id = static_cast<uint32_t>(item.get_group(0));
  const uint32_t ch_tile_idx = group_id % params.num_channel_tiles;
  const uint32_t rem_group = group_id / params.num_channel_tiles;
  const uint32_t row_tile_idx = rem_group % params.num_row_tiles;
  const uint32_t batch_idx = rem_group / params.num_row_tiles;

  const uint32_t ch_start = ch_tile_idx * kChPerWG;
  const uint32_t valid_ch = sycl::min<uint32_t>(
      kChPerWG, static_cast<uint32_t>(params.channels) - ch_start);
  const uint32_t row_start = row_tile_idx * kRowsPerWG;
  const uint32_t valid_rows = sycl::min<uint32_t>(
      kRowsPerWG, static_cast<uint32_t>(params.out_height) - row_start);
  const uint32_t valid_row_vecs = (valid_ch * kKernelH * 2u + 15u) >> 4;
  const int in_row_base =
      static_cast<int>(row_start) + params.pad_h - (kKernelH - 1);

  auto* slm_raw = static_cast<col2im_detail::Vec16B*>(
      syclexp::get_work_group_scratch_memory());
  auto* slm_tile = sycl::address_space_cast<
                       sycl::access::address_space::local_space,
                       sycl::access::decorated::no>(slm_raw)
                       .get();

  col2im_detail::Vec16B loaded[kLoadUnroll];
#pragma unroll
  for (int u = 0; u < kLoadUnroll; ++u) {
    const uint32_t i = local_id + u * kWGSize;
    loaded[u][0] = 0u;
    loaded[u][1] = 0u;
    loaded[u][2] = 0u;
    loaded[u][3] = 0u;
    if (i < static_cast<uint32_t>(kNumLoadVecs)) {
      const uint32_t ri = i / kRowVecs;
      const uint32_t col = i - ri * kRowVecs;
      const int in_row = in_row_base + static_cast<int>(ri);
      if (static_cast<uint32_t>(in_row) <
              static_cast<uint32_t>(params.col_height) &&
          col < valid_row_vecs) {
        loaded[u] = params.in_ptr
                        [(batch_idx * params.num_blocks +
                          static_cast<uint32_t>(in_row)) *
                             params.global_row_vecs +
                         ch_tile_idx * kRowVecs + col];
      }
    }
  }
#pragma unroll
  for (int u = 0; u < kLoadUnroll; ++u) {
    const uint32_t i = local_id + u * kWGSize;
    if (i < static_cast<uint32_t>(kNumLoadVecs)) {
      const uint32_t ri = i / kRowVecs;
      const uint32_t col = i - ri * kRowVecs;
      slm_tile[ri * kRowVecs + (ri >> 3) * kSkewVecs + col] = loaded[u];
    }
  }
  sycl::group_barrier(item.get_group());

  // Map each 16-item subgroup to 2 channels of the same parity x 8 chunks of
  // 8 consecutive output rows, so paired 32-bit SLM gathers are uniform within
  // each subgroup.
  const auto sg = item.get_sub_group();
  const uint32_t sg_id = sg.get_group_id()[0];
  const uint32_t sg_lid = sg.get_local_id()[0];
  const uint32_t parity = sg_id & 1u;
  const uint32_t ch_local = (((sg_id >> 1) << 1) | (sg_lid >> 3)) * 2u + parity;
  const uint32_t row_chunk = sg_lid & 7u;

  const auto* slm_u32 = reinterpret_cast<const uint32_t*>(slm_tile);
  const uint32_t base_u32 = (row_chunk * (8 * kRowElems + kSkewElems) +
                             ch_local * kKernelH - parity) >>
      1;
  OutVec out_vec;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    out_vec[j] = static_cast<T>(0);
  }
  if (parity) {
    col2im_detail::gather_1d_paired<T, kKernelH, 1>(out_vec, slm_u32, base_u32);
  } else {
    col2im_detail::gather_1d_paired<T, kKernelH, 0>(out_vec, slm_u32, base_u32);
  }
  if (ch_local < valid_ch && row_chunk * 8u < valid_rows) {
    const uint32_t out_vec_idx =
        (batch_idx * params.channels + ch_start + ch_local) *
            (static_cast<uint32_t>(params.out_height) >> 3) +
        (row_start >> 3) + row_chunk;
    reinterpret_cast<OutVec*>(params.out_ptr)[out_vec_idx] = out_vec;
  }
}

namespace {

template <typename T, int kKernelH>
bool launch_col2im_1d_permuted(
    const col2im_detail::Col2Im1DPermutedParams& params,
    int64_t num_tasks) {
  constexpr auto kfn = col2im_1d_permuted_kernel_impl<T, kKernelH>;
  constexpr int kWGSize = col2im_detail::kCol1DWGSize;
  constexpr int kRowVecs = 2 * kKernelH;
  constexpr int kTileRows = col2im_detail::kCol1DRows + kKernelH - 1;
  constexpr int kSlmTileVecs =
      (kTileRows - 1) * kRowVecs + ((kTileRows - 1) >> 3) + kRowVecs;
  constexpr int kSlmBytes = kSlmTileVecs * sizeof(col2im_detail::Vec16B);
  if (static_cast<int64_t>(at::xpu::getKernelMaxWorkGroupSize<kfn>()) <
      kWGSize) {
    return false;
  }
  sycl_kernel_submit<kfn>(
      num_tasks * kWGSize,
      kWGSize,
      at::xpu::getCurrentSYCLQueue(),
      kSlmBytes,
      params);
  return true;
}

template <typename T>
bool dispatch_col2im_1d_permuted(
    int kernel_h,
    const col2im_detail::Col2Im1DPermutedParams& params,
    int64_t num_tasks) {
  switch (kernel_h) {
    case 3:
      return launch_col2im_1d_permuted<T, 3>(params, num_tasks);
    case 5:
      return launch_col2im_1d_permuted<T, 5>(params, num_tasks);
    case 7:
      return launch_col2im_1d_permuted<T, 7>(params, num_tasks);
    case 9:
      return launch_col2im_1d_permuted<T, 9>(params, num_tasks);
    default:
      return false;
  }
}

template <typename T, int kMaxCoverH, int kMaxCoverW>
bool launch_col2im_tiled(
    const col2im_detail::Col2ImTileParams& params,
    int64_t num_tasks) {
  constexpr auto kfn = col2im_tiled_kernel_impl<T, kMaxCoverH, kMaxCoverW>;
  if (static_cast<int64_t>(at::xpu::getKernelMaxWorkGroupSize<kfn>()) <
      params.wg_size) {
    return false;
  }
  const int slm_bytes = static_cast<int>(
      static_cast<int64_t>(params.slm_tile_vecs + 1) *
          sizeof(col2im_detail::Vec16B) +
      (static_cast<int64_t>(params.out_width) * kMaxCoverW +
       static_cast<int64_t>(params.rows_per_tile) * kMaxCoverH) *
          sizeof(int));
  sycl_kernel_submit<kfn>(
      num_tasks * params.wg_size,
      params.wg_size,
      at::xpu::getCurrentSYCLQueue(),
      slm_bytes,
      params);
  return true;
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

bool try_col2im_fast_path(
    const Tensor& input_,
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
  using col2im_detail::ceil_div;
  using col2im_detail::U32Divider;

  if (dilation_h != 1 || dilation_w != 1) {
    return false;
  }
  const auto dtype = input_.scalar_type();
  if (dtype != at::kHalf && dtype != at::kBFloat16 && dtype != at::kFloat) {
    return false;
  }
  if (output.scalar_type() != dtype || !output.is_contiguous() ||
      output.is_alias_of(input_)) {
    return false;
  }
  if (input_.dim() != 2 && input_.dim() != 3) {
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

  const Tensor in3 = input_.dim() == 2 ? input_.unsqueeze(0) : input_;
  const int64_t batch_size = in3.size(0);
  const int64_t col_channels = in3.size(1);
  const int64_t num_blocks = in3.size(2);
  const int64_t kernel_area = kernel_h * kernel_w;
  if (batch_size <= 0 || col_channels <= 0 || num_blocks <= 0 ||
      kernel_area <= 0 || batch_size > kMaxInt || col_channels > kMaxInt ||
      num_blocks > kMaxInt) {
    return false;
  }
  if (col_channels % kernel_area != 0) {
    return false;
  }
  const int64_t channels = col_channels / kernel_area;
  const int64_t col_height =
      (out_height + 2 * pad_h - (kernel_h - 1) - 1) / stride_h + 1;
  const int64_t col_width =
      (out_width + 2 * pad_w - (kernel_w - 1) - 1) / stride_w + 1;
  if (col_height <= 0 || col_width <= 0 || col_height > kMaxInt ||
      col_width > kMaxInt || col_height * col_width != num_blocks) {
    return false;
  }
  if (output.numel() != batch_size * channels * out_height * out_width) {
    return false;
  }
  if (in3.numel() >= (int64_t(1) << 31) ||
      output.numel() >= (int64_t(1) << 31)) {
    return false;
  }

  const int elem_bytes = static_cast<int>(input_.element_size());
  const int vec_elems = 16 / elem_bytes;
  if ((out_height * out_width) % vec_elems != 0) {
    return false;
  }
  if (reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 != 0) {
    return false;
  }

  bool is_permuted = false;
  if (in3.is_contiguous()) {
    if (reinterpret_cast<uintptr_t>(in3.const_data_ptr()) % 16 != 0 ||
        in3.numel() % vec_elems != 0) {
      return false;
    }
    is_permuted = false;
  } else if (in3.transpose(1, 2).is_contiguous()) {
    is_permuted = true;
    if ((col_channels * elem_bytes) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(in3.const_data_ptr()) % 16 != 0) {
      return false;
    }
  } else {
    return false;
  }

  const int64_t dev_slm_bytes =
      static_cast<int64_t>(at::xpu::getDeviceLocalMemSize());

  // Specialized path for 1-D permuted 16-bit unit-stride folds.
  if (is_permuted && elem_bytes == 2 && kernel_w == 1 && stride_w == 1 &&
      pad_w == 0 && out_width == 1 && stride_h == 1 && col_width == 1 &&
      out_height % 8 == 0 &&
      (kernel_h == 3 || kernel_h == 5 || kernel_h == 7 || kernel_h == 9)) {
    col2im_detail::Col2Im1DPermutedParams cp{};
    cp.in_ptr = static_cast<const col2im_detail::Vec16B*>(in3.const_data_ptr());
    cp.out_ptr = static_cast<char*>(output.data_ptr());
    cp.channels = static_cast<int>(channels);
    cp.out_height = static_cast<int>(out_height);
    cp.col_height = static_cast<int>(col_height);
    cp.pad_h = static_cast<int>(pad_h);
    cp.num_blocks = static_cast<int>(num_blocks);
    cp.global_row_vecs = static_cast<int>(col_channels * elem_bytes / 16);
    cp.num_channel_tiles = static_cast<int>(
        ceil_div(channels, col2im_detail::kCol1DChannelsPerWG));
    cp.num_row_tiles =
        static_cast<int>(ceil_div(out_height, col2im_detail::kCol1DRows));

    const int64_t tile_rows = col2im_detail::kCol1DRows + kernel_h - 1;
    const int64_t row_vecs = 2 * kernel_h;
    const int64_t col_slm_bytes =
        ((tile_rows - 1) * row_vecs + ((tile_rows - 1) >> 3) + row_vecs) *
        static_cast<int64_t>(sizeof(col2im_detail::Vec16B));
    const int64_t num_tasks =
        batch_size * cp.num_channel_tiles * cp.num_row_tiles;
    if (num_tasks >= (int64_t(1) << 31) || col_slm_bytes > dev_slm_bytes) {
      return false;
    }
    if (dtype == at::kHalf) {
      return dispatch_col2im_1d_permuted<c10::Half>(
          static_cast<int>(kernel_h), cp, num_tasks);
    }
    return dispatch_col2im_1d_permuted<c10::BFloat16>(
        static_cast<int>(kernel_h), cp, num_tasks);
  }

  const int max_cover_h_req = static_cast<int>((kernel_h - 1) / stride_h + 1);
  const int max_cover_w_req = static_cast<int>((kernel_w - 1) / stride_w + 1);
  int cover_class = 0;
  if (max_cover_h_req <= 1 && max_cover_w_req <= 1) {
    cover_class = 0;
  } else if (max_cover_h_req <= 2 && max_cover_w_req <= 2) {
    cover_class = 1;
  } else if (max_cover_h_req <= 9 && max_cover_w_req <= 1) {
    cover_class = 2;
  } else if (max_cover_h_req <= 4 && max_cover_w_req <= 4) {
    cover_class = 3;
  } else {
    return false;
  }
  const int max_cover_h = cover_class == 0
      ? 1
      : (cover_class == 1 ? 2 : (cover_class == 2 ? 9 : 4));
  const int max_cover_w = cover_class == 0
      ? 1
      : (cover_class == 1 ? 2 : (cover_class == 2 ? 1 : 4));

  const auto* dev_prop = at::xpu::getCurrentDeviceProperties();
  const int64_t slots_per_core = std::max<int64_t>(
      1,
      static_cast<int64_t>(at::xpu::getDeviceEUCountPerXeCore()) *
          static_cast<int64_t>(dev_prop->gpu_hw_threads_per_eu));

  using PlanKey = std::array<int64_t, 15>;
  static thread_local std::map<PlanKey, col2im_detail::TilePlan> plan_cache;
  const PlanKey key{
      is_permuted ? 1 : 0,
      channels,
      kernel_h,
      kernel_w,
      stride_h,
      pad_h,
      out_height,
      out_width,
      col_height,
      col_width,
      elem_bytes,
      max_cover_h,
      max_cover_w,
      dev_slm_bytes,
      slots_per_core};
  auto it = plan_cache.find(key);
  if (it == plan_cache.end()) {
    if (plan_cache.size() >= 1024) {
      plan_cache.clear();
    }
    it = plan_cache
             .emplace(
                 key,
                 col2im_detail::make_tile_plan(
                     is_permuted,
                     static_cast<int>(channels),
                     static_cast<int>(kernel_h),
                     static_cast<int>(kernel_w),
                     static_cast<int>(stride_h),
                     static_cast<int>(pad_h),
                     static_cast<int>(out_height),
                     static_cast<int>(out_width),
                     static_cast<int>(col_height),
                     static_cast<int>(col_width),
                     elem_bytes,
                     max_cover_h,
                     max_cover_w,
                     dev_slm_bytes,
                     slots_per_core))
             .first;
  }
  const col2im_detail::TilePlan& plan = it->second;
  if (!plan.valid) {
    return false;
  }
  const int64_t tile_slm_bytes = static_cast<int64_t>(plan.slm_tile_vecs + 1) *
          static_cast<int64_t>(sizeof(col2im_detail::Vec16B)) +
      (static_cast<int64_t>(out_width) * max_cover_w +
       static_cast<int64_t>(plan.rows_per_tile) * max_cover_h) *
          static_cast<int64_t>(sizeof(int));
  const int64_t num_tasks =
      batch_size * plan.num_channel_tiles * plan.num_row_tiles;
  if (num_tasks >= (int64_t(1) << 31) || tile_slm_bytes > dev_slm_bytes) {
    return false;
  }

  col2im_detail::Col2ImTileParams params{};
  params.in_ptr = static_cast<const char*>(in3.const_data_ptr());
  params.out_ptr = static_cast<char*>(output.data_ptr());
  params.batch_size = static_cast<int>(batch_size);
  params.channels = static_cast<int>(channels);
  params.out_height = static_cast<int>(out_height);
  params.out_width = static_cast<int>(out_width);
  params.col_height = static_cast<int>(col_height);
  params.col_width = static_cast<int>(col_width);
  params.kernel_h = static_cast<int>(kernel_h);
  params.kernel_w = static_cast<int>(kernel_w);
  params.stride_h = static_cast<int>(stride_h);
  params.stride_w = static_cast<int>(stride_w);
  params.pad_h = static_cast<int>(pad_h);
  params.pad_w = static_cast<int>(pad_w);
  params.num_blocks = static_cast<int>(num_blocks);
  params.kernel_area = static_cast<int>(kernel_area);
  params.col_channels = static_cast<int>(col_channels);
  params.is_permuted = is_permuted ? 1 : 0;
  params.channels_per_tile = plan.channels_per_tile;
  params.rows_per_tile = plan.rows_per_tile;
  params.num_channel_tiles = plan.num_channel_tiles;
  params.num_row_tiles = plan.num_row_tiles;
  params.wg_size = plan.wg_size;
  params.slm_tile_vecs = plan.slm_tile_vecs;

  if (is_permuted) {
    params.slm_row_vecs = static_cast<int>(
        static_cast<int64_t>(plan.channels_per_tile) * kernel_area *
        elem_bytes / 16);
    params.global_row_vecs = static_cast<int>(col_channels * elem_bytes / 16);
    const int slm_row_elems = params.slm_row_vecs * vec_elems;
    params.slm_kh_stride = static_cast<int>(kernel_w);
    params.slm_kw_stride = 1;
    params.slm_oh_stride = static_cast<int>(col_width) * slm_row_elems;
    params.slm_ow_stride = slm_row_elems;
    params.slm_ch_stride = static_cast<int>(kernel_area);
  } else {
    params.slm_row_vecs = 1;
    params.global_row_vecs = 1;
    params.slm_kh_stride = static_cast<int>(kernel_w * num_blocks);
    params.slm_kw_stride = static_cast<int>(num_blocks);
    params.slm_oh_stride = static_cast<int>(col_width);
    params.slm_ow_stride = 1;
    params.slm_ch_stride = static_cast<int>(kernel_area * num_blocks);
  }

  const int tail_ch = static_cast<int>(channels) -
      (plan.num_channel_tiles - 1) * plan.channels_per_tile;
  const int tail_rows = static_cast<int>(out_height) -
      (plan.num_row_tiles - 1) * plan.rows_per_tile;
  params.full_ch_vecs = static_cast<int>(ceil_div(
      static_cast<int64_t>(plan.channels_per_tile) * kernel_area * elem_bytes,
      16));
  params.tail_ch_vecs = static_cast<int>(
      ceil_div(static_cast<int64_t>(tail_ch) * kernel_area * elem_bytes, 16));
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
  Tensor input = input_;
  if (input.dim() == 2) {
    batched_input = false;
    // Snapshot aliased input (e.g. out=self with transposed strides) before
    // output.resize_() overwrites its strides or storage.
    if (output.is_alias_of(input)) {
      input = input.clone(at::MemoryFormat::Contiguous);
    }
    input = input.view({1, input.size(0), input.size(1)});
  }

  auto batch_size = input.size(0);
  auto n_input_plane = input.size(1);
  auto n_output_plane = n_input_plane / (kernel_width * kernel_height);

  output.resize_({batch_size, n_output_plane, output_height, output_width});

  // Try fast path (single launch, SLM-staged, no contiguous() copy).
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

  // Fallback: per-image launch with contiguous input copy.
  Tensor input_contig = input.contiguous();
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

        for (int64_t elt = 0; elt < batch_size; elt++) {
          auto input_n = input_contig.select(0, elt);
          auto output_n = output.select(0, elt);
          col2im_per_image_launch<scalar_t>(
              input_n.const_data_ptr<scalar_t>(),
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
              output_n.data_ptr<scalar_t>());
        }
        if (!batched_input) {
          output.resize_({n_output_plane, output_height, output_width});
        }
      });
}

} // namespace at::native::xpu
