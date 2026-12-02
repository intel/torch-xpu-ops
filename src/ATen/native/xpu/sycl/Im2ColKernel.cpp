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
 */

#include <ATen/Dispatch.h>
#include <comm/xpu_aten.h>

#include <ATen/native/im2col_shape_check.h>
#include <ATen/xpu/XPUContext.h>
#include <comm/Runtime.h>
#include <comm/SYCLContext.h>

#include <ATen/native/xpu/sycl/Im2ColKernel.h>
#include <ATen/native/xpu/sycl/MemoryAccessUtils.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace at::native::xpu {

// ---------------------------------------------------------------------------
// General per-image fallback kernel (one work-item per output window)
// ---------------------------------------------------------------------------

template <typename T>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void im2col_kernel_func(
    const T* in_data,
    const int64_t channels,
    const int64_t height,
    const int64_t width,
    const int64_t height_col,
    const int64_t width_col,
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
  if (id >= channels * height_col * width_col) {
    return;
  }

  int64_t w_out = id % width_col;
  id /= width_col;

  int64_t h_out = id % height_col;
  int64_t channel_in = id / height_col;
  int64_t channel_out = channel_in * kernel_h * kernel_w;
  int64_t h_in = h_out * stride_h - pad_h;
  int64_t w_in = w_out * stride_w - pad_w;

  out_ptr += (channel_out * height_col + h_out) * width_col + w_out;
  in_ptr += (channel_in * height + h_in) * width + w_in;

  for (int64_t i = 0; i < kernel_h; ++i) {
    for (int64_t j = 0; j < kernel_w; ++j) {
      int64_t h = h_in + i * dilation_h;
      int64_t w = w_in + j * dilation_w;
      *out_ptr = (h >= 0 && w >= 0 && h < height && w < width)
          ? in_ptr[i * dilation_h * width + j * dilation_w]
          : static_cast<T>(0);
      out_ptr += height_col * width_col;
    }
  }
}

template <typename T>
static void im2col_per_image_launch(
    const T* data_im,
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
    T* data_col) {
  const int64_t height_col = output_height;
  const int64_t width_col = output_width;
  auto& sycl_queue = at::xpu::getCurrentSYCLQueue();
  auto total_threads = channels * output_width * output_height;

  int64_t local_range =
      at::xpu::getKernelMaxWorkGroupSize<im2col_kernel_func<T>>();
  int64_t global_range =
      ((total_threads + local_range - 1) / local_range) * local_range;

  sycl_kernel_submit<im2col_kernel_func<T>>(
      global_range,
      local_range,
      sycl_queue,
      0,
      data_im,
      channels,
      height,
      width,
      height_col,
      width_col,
      kernel_h,
      kernel_w,
      pad_h,
      pad_w,
      stride_h,
      stride_w,
      dilation_h,
      dilation_w,
      data_col);
}

// ---------------------------------------------------------------------------
// Fast path: single-launch persistent work-groups over SLM channel-block tiles
// ---------------------------------------------------------------------------

namespace im2col_detail {

template <int kElemBytes>
struct RawBits;
template <>
struct RawBits<2> {
  using type = uint16_t;
};
template <>
struct RawBits<4> {
  using type = uint32_t;
};

enum class LoaderKind : int {
  kChannelsLastVec = 0,
  kPlaneVec = 1,
  kGenericStrided = 2,
};

struct Im2ColTileParams {
  int64_t batch_stride;
  int64_t channel_stride;
  int64_t height_stride;
  int64_t width_stride;
  int pixel_stride; // Channels-last stride between consecutive spatial pixels
  int channels;
  int height;
  int width;
  int plane_size; // height * width
  int padded_plane_size; // round_up(plane_size + 1, vec_elems)
  int out_cols; // out_height * out_width
  int out_width;
  int kernel_width;
  int kernel_area; // kernel_h * kernel_w
  int channel_out_elems; // kernel_area * out_cols (>= 3 * vec_elems)
  int pad_h;
  int pad_w;
  int stride_h;
  int stride_w;
  int dilation_h;
  int dilation_w;
  int channels_per_tile;
  int tiles_per_image; // ceil(channels / channels_per_tile)
  int total_tiles; // batch_size * tiles_per_image
  // Shifted-row uint16 SLM offset table:
  //   num_phase_rows = vec_elems / g, where g = gcd(channel_out_elems,
  //   vec_elems) and phase_gcd_shift = log2(g). Row stride table_row_stride =
  //   round_up(channel_out_elems + 2 * vec_elems, vec_elems) lets every aligned
  //   vec_elems gather read one aligned TableVec without channel-wrap branches.
  int table_row_stride;
  int num_phase_rows;
  int phase_gcd_shift;
  int slm_pixel_bytes; // Byte stride between adjacent pixels in SLM
  int slm_channel_bytes; // Byte stride between adjacent channels in SLM
  // Precomputed step increments for division-free inner loops:
  //   gather: (wg_size * vec_elems) /% channel_out_elems
  //   plane loader: (wg_size * vec_elems) /% plane_size
  int gather_step_channels;
  int gather_step_offset;
  int plane_step_channels;
  int plane_step_pixels;
  int loads_per_item; // Max 16-byte global vector loads per work-item per tile
};

struct TileDesc {
  int batch_idx;
  int channel_start;
  int valid_channels;
};

// Scalar register buffer for 16-byte prefetched vectors to keep IGC from
// spilling struct-of-array allocations in register-heavy channel-vector paths.
template <int kMaxLoads>
struct PrefetchBuffer {
  uint32_t w0[kMaxLoads];
  uint32_t w1[kMaxLoads];
  uint32_t w2[kMaxLoads];
  uint32_t w3[kMaxLoads];
  int slm_byte_offset[kMaxLoads];
};

inline TileDesc decode_tile(const Im2ColTileParams& params, int tile_idx) {
  TileDesc tile;
  tile.batch_idx = tile_idx / params.tiles_per_image;
  tile.channel_start = (tile_idx - tile.batch_idx * params.tiles_per_image) *
      params.channels_per_tile;
  tile.valid_channels =
      sycl::min(params.channels_per_tile, params.channels - tile.channel_start);
  return tile;
}

template <int kElemBytes, LoaderKind kLoader, int kMaxLoads>
inline void prefetch_tile_to_regs(
    const typename RawBits<kElemBytes>::type* in_ptr,
    const Im2ColTileParams& params,
    const TileDesc& tile,
    int local_id,
    int wg_size,
    PrefetchBuffer<kMaxLoads>& buf) {
  using ElemBits = typename RawBits<kElemBytes>::type;
  using WordVec = memory::aligned_vector<uint32_t, 4>;
  constexpr int kVecElems = 16 / kElemBytes;

  const ElemBits* tile_src = in_ptr +
      static_cast<int64_t>(tile.batch_idx) * params.batch_stride +
      static_cast<int64_t>(tile.channel_start) * params.channel_stride;

  if constexpr (kLoader == LoaderKind::kChannelsLastVec) {
    const int ch_vecs = tile.valid_channels / kVecElems;
    const int total_vecs = params.plane_size * ch_vecs;
    const int step_pix = wg_size / ch_vecs;
    const int step_ch_vec = wg_size - step_pix * ch_vecs;
    int pix_idx = local_id / ch_vecs;
    int ch_vec_idx = local_id - pix_idx * ch_vecs;
#pragma unroll
    for (int j = 0; j < kMaxLoads; ++j) {
      const int valid_mask =
          -static_cast<int>(local_id + j * wg_size < total_vecs);
      buf.slm_byte_offset[j] =
          ((pix_idx * params.channels_per_tile + ch_vec_idx * kVecElems) *
           kElemBytes) |
          ~valid_mask;
      const int src_offset =
          (pix_idx * params.pixel_stride + ch_vec_idx * kVecElems) & valid_mask;
      const WordVec vec =
          *reinterpret_cast<const WordVec*>(tile_src + src_offset);
      buf.w0[j] = vec[0];
      buf.w1[j] = vec[1];
      buf.w2[j] = vec[2];
      buf.w3[j] = vec[3];

      ch_vec_idx += step_ch_vec;
      pix_idx += step_pix;
      const int wrap = -static_cast<int>(ch_vec_idx >= ch_vecs);
      ch_vec_idx -= ch_vecs & wrap;
      pix_idx -= wrap;
    }
  } else {
    const int total_vecs =
        tile.valid_channels * (params.plane_size / kVecElems);
    const int ch_stride = static_cast<int>(params.channel_stride);
    const int elem_linear = local_id * kVecElems;
    int ch_idx = elem_linear / params.plane_size;
    int pix_idx = elem_linear - ch_idx * params.plane_size;
#pragma unroll
    for (int j = 0; j < kMaxLoads; ++j) {
      const int valid_mask =
          -static_cast<int>(local_id + j * wg_size < total_vecs);
      buf.slm_byte_offset[j] =
          ((ch_idx * params.padded_plane_size + pix_idx) * kElemBytes) |
          ~valid_mask;
      const int src_offset = (ch_idx * ch_stride + pix_idx) & valid_mask;
      const WordVec vec =
          *reinterpret_cast<const WordVec*>(tile_src + src_offset);
      buf.w0[j] = vec[0];
      buf.w1[j] = vec[1];
      buf.w2[j] = vec[2];
      buf.w3[j] = vec[3];

      pix_idx += params.plane_step_pixels;
      ch_idx += params.plane_step_channels;
      const int wrap = -static_cast<int>(pix_idx >= params.plane_size);
      pix_idx -= params.plane_size & wrap;
      ch_idx -= wrap;
    }
  }
}

template <int kElemBytes, LoaderKind kLoader, int kMaxLoads>
inline void store_tile_to_slm(
    const typename RawBits<kElemBytes>::type* in_ptr,
    const Im2ColTileParams& params,
    const TileDesc& tile,
    int local_id,
    int wg_size,
    char* slm_data,
    const PrefetchBuffer<kMaxLoads>& buf) {
  using ElemBits = typename RawBits<kElemBytes>::type;
  using WordVec = memory::aligned_vector<uint32_t, 4>;

  if constexpr (kLoader == LoaderKind::kGenericStrided) {
    auto* slm_elems = reinterpret_cast<ElemBits*>(slm_data);
    const ElemBits* tile_src = in_ptr +
        static_cast<int64_t>(tile.batch_idx) * params.batch_stride +
        static_cast<int64_t>(tile.channel_start) * params.channel_stride;
    const int total_elems = tile.valid_channels * params.plane_size;
    for (int m = local_id; m < total_elems; m += wg_size) {
      const int ch_idx = m / params.plane_size;
      const int pix_idx = m - ch_idx * params.plane_size;
      const int h = pix_idx / params.width;
      const int w = pix_idx - h * params.width;
      slm_elems[ch_idx * params.padded_plane_size + pix_idx] = tile_src
          [ch_idx * params.channel_stride + h * params.height_stride +
           w * params.width_stride];
    }
  } else {
#pragma unroll
    for (int j = 0; j < kMaxLoads; ++j) {
      if (buf.slm_byte_offset[j] >= 0) {
        WordVec vec;
        vec[0] = buf.w0[j];
        vec[1] = buf.w1[j];
        vec[2] = buf.w2[j];
        vec[3] = buf.w3[j];
        *reinterpret_cast<WordVec*>(slm_data + buf.slm_byte_offset[j]) = vec;
      }
    }
  }
}

template <int kElemBytes, LoaderKind kLoader>
inline void init_slm_zero_and_offset_table(
    const Im2ColTileParams& params,
    int local_id,
    int wg_size,
    char* slm_data,
    uint16_t* slm_table) {
  using ElemBits = typename RawBits<kElemBytes>::type;
  auto* slm_elems = reinterpret_cast<ElemBits*>(slm_data);

  // Initialize the sentinel zero pixel slot used for out-of-bounds padding.
  if constexpr (kLoader == LoaderKind::kChannelsLastVec) {
    for (int c = local_id; c < params.channels_per_tile; c += wg_size) {
      slm_elems[params.plane_size * params.channels_per_tile + c] = ElemBits(0);
    }
  } else {
    for (int c = local_id; c < params.channels_per_tile; c += wg_size) {
      slm_elems[c * params.padded_plane_size + params.plane_size] = ElemBits(0);
    }
  }

  // Build shifted-row uint16 SLM byte-offset table once per persistent WG.
  const uint16_t zero_byte_offset =
      static_cast<uint16_t>(params.plane_size * params.slm_pixel_bytes);
  for (int col_idx = local_id; col_idx < params.out_cols; col_idx += wg_size) {
    const int out_h = col_idx / params.out_width;
    const int out_w = col_idx - out_h * params.out_width;
    const int base_h = out_h * params.stride_h - params.pad_h;
    const int base_w = out_w * params.stride_w - params.pad_w;
    int kh = 0;
    int kw = 0;
    for (int k_idx = 0; k_idx < params.kernel_area; ++k_idx) {
      const int in_h = base_h + kh * params.dilation_h;
      const int in_w = base_w + kw * params.dilation_w;
      const int slm_offset =
          (static_cast<unsigned>(in_h) < static_cast<unsigned>(params.height) &&
           static_cast<unsigned>(in_w) < static_cast<unsigned>(params.width))
          ? (in_h * params.width + in_w) * params.slm_pixel_bytes
          : params.plane_size * params.slm_pixel_bytes;
      const int ch_offset = k_idx * params.out_cols + col_idx;
      for (int phase_row = 0; phase_row < params.num_phase_rows; ++phase_row) {
        const int shift = phase_row << params.phase_gcd_shift;
        uint16_t* row_ptr = slm_table + phase_row * params.table_row_stride;
        row_ptr[ch_offset + shift] = static_cast<uint16_t>(slm_offset);
        if (ch_offset + shift + params.channel_out_elems <
            params.table_row_stride) {
          row_ptr[ch_offset + shift + params.channel_out_elems] =
              static_cast<uint16_t>(slm_offset + params.slm_channel_bytes);
        }
        if (ch_offset < shift) {
          row_ptr[ch_offset] = zero_byte_offset;
        }
      }
      if (++kw == params.kernel_width) {
        kw = 0;
        ++kh;
      }
    }
  }
}

template <int kElemBytes>
inline void gather_tile_to_output(
    typename RawBits<kElemBytes>::type* out_ptr,
    const Im2ColTileParams& params,
    const TileDesc& tile,
    int local_id,
    int wg_size,
    const char* slm_data,
    const uint16_t* slm_table) {
  using ElemBits = typename RawBits<kElemBytes>::type;
  constexpr int kVecElems = 16 / kElemBytes;
  constexpr int kLogVecElems = kVecElems == 8 ? 3 : 2;
  using ElemVec = memory::aligned_vector<ElemBits, kVecElems>;
  using TableVec = memory::aligned_vector<uint16_t, kVecElems>;

  const int ch_out_elems = params.channel_out_elems;
  const int64_t out_begin =
      (static_cast<int64_t>(tile.batch_idx) * params.channels +
       tile.channel_start) *
      ch_out_elems;
  const int64_t out_end =
      out_begin + static_cast<int64_t>(tile.valid_channels) * ch_out_elems;

  const int head_misalign = static_cast<int>(out_begin & (kVecElems - 1));
  const int64_t aligned_begin = out_begin - head_misalign;
  const int num_vec_groups = static_cast<int>(
      ((out_end + kVecElems - 1) >> kLogVecElems) -
      (out_begin >> kLogVecElems));
  const int first_full_vec = head_misalign ? 1 : 0;
  const int tail_rem = static_cast<int>(out_end & (kVecElems - 1));
  const int end_full_vec = num_vec_groups - (tail_rem ? 1 : 0);

  ElemBits* aligned_out = out_ptr + aligned_begin;
  int vec_idx = first_full_vec + local_id;
  const int rel_elem = vec_idx * kVecElems - head_misalign;
  int ch_rel = rel_elem / ch_out_elems;
  int elem_in_ch = rel_elem - ch_rel * ch_out_elems;

  for (; vec_idx < end_full_vec; vec_idx += wg_size) {
    const int phase_shift = (-elem_in_ch) & (kVecElems - 1);
    const TableVec offsets = *reinterpret_cast<const TableVec*>(
        slm_table +
        (phase_shift >> params.phase_gcd_shift) * params.table_row_stride +
        elem_in_ch + phase_shift);
    const char* ch_slm = slm_data + ch_rel * params.slm_channel_bytes;
    ElemVec out_vec;
#pragma unroll
    for (int i = 0; i < kVecElems; ++i) {
      out_vec[i] = *reinterpret_cast<const ElemBits*>(ch_slm + offsets[i]);
    }
    *reinterpret_cast<ElemVec*>(aligned_out + vec_idx * kVecElems) = out_vec;

    elem_in_ch += params.gather_step_offset;
    ch_rel += params.gather_step_channels;
    if (elem_in_ch >= ch_out_elems) {
      elem_in_ch -= ch_out_elems;
      ++ch_rel;
    }
  }

  // Handle unaligned leading / trailing elements with scalar writes.
  const bool do_head = head_misalign && local_id == 0;
  const bool do_tail = tail_rem && local_id == wg_size - 1;
  if (do_head || do_tail) {
    const int elem_lo =
        do_head ? 0 : static_cast<int>((out_end - tail_rem) - out_begin);
    const int elem_hi = do_head ? (kVecElems - head_misalign)
                                : static_cast<int>(out_end - out_begin);
    for (int rel = elem_lo; rel < elem_hi; ++rel) {
      const int c = rel / ch_out_elems;
      const int r = rel - c * ch_out_elems;
      out_ptr[out_begin + rel] = *reinterpret_cast<const ElemBits*>(
          slm_data + c * params.slm_channel_bytes + slm_table[r]);
    }
  }
}

// Register-transposed channel-vector gather when pixel-major SLM layout and
// channel_out_elems % kVecElems == 0: each work-item loads kVecElems aligned
// 16-byte vectors from SLM, transposes kVecElems x kVecElems in registers, and
// emits kVecElems aligned 16-byte global stores.
template <int kElemBytes>
inline void gather_channel_vec_to_output(
    typename RawBits<kElemBytes>::type* out_ptr,
    const Im2ColTileParams& params,
    const TileDesc& tile,
    int local_id,
    int wg_size,
    const char* slm_data,
    const uint16_t* slm_table) {
  using ElemBits = typename RawBits<kElemBytes>::type;
  constexpr int kVecElems = 16 / kElemBytes;
  using ElemVec = memory::aligned_vector<ElemBits, kVecElems>;
  using TableVec = memory::aligned_vector<uint16_t, kVecElems>;

  const int ch_out_elems = params.channel_out_elems;
  const int col_vecs = ch_out_elems / kVecElems;
  const int total_blocks = (tile.valid_channels / kVecElems) * col_vecs;
  ElemBits* tile_out = out_ptr +
      (static_cast<int64_t>(tile.batch_idx) * params.channels +
       tile.channel_start) *
          ch_out_elems;

  for (int blk = local_id; blk < total_blocks; blk += wg_size) {
    const int ch_vec_idx = blk / col_vecs;
    const int col_vec_idx = blk - ch_vec_idx * col_vecs;
    const TableVec offsets =
        *reinterpret_cast<const TableVec*>(slm_table + col_vec_idx * kVecElems);
    const char* ch_slm = slm_data + ch_vec_idx * 16;

    ElemVec loaded[kVecElems];
#pragma unroll
    for (int i = 0; i < kVecElems; ++i) {
      loaded[i] = *reinterpret_cast<const ElemVec*>(ch_slm + offsets[i]);
    }

    ElemBits* blk_out = tile_out + (ch_vec_idx * kVecElems) * ch_out_elems +
        col_vec_idx * kVecElems;
#pragma unroll
    for (int c = 0; c < kVecElems; ++c) {
      ElemVec transposed;
#pragma unroll
      for (int i = 0; i < kVecElems; ++i) {
        transposed[i] = loaded[i][c];
      }
      *reinterpret_cast<ElemVec*>(blk_out + c * ch_out_elems) = transposed;
    }
  }
}

inline int64_t round_up(int64_t val, int64_t align) {
  return (val + align - 1) / align * align;
}

} // namespace im2col_detail

template <
    int kElemBytes,
    im2col_detail::LoaderKind kLoader,
    int kMaxLoads,
    bool kUseChannelVecGather>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<16>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void im2col_tiled_kernel_impl(
    const void* in_raw,
    void* out_raw,
    im2col_detail::Im2ColTileParams params,
    int slm_table_byte_offset) {
  using ElemBits = typename im2col_detail::RawBits<kElemBytes>::type;
  auto item = syclext::this_work_item::get_nd_item<1>();
  const int local_id = static_cast<int>(item.get_local_id(0));
  const int wg_size = static_cast<int>(item.get_local_range(0));
  const int num_groups = static_cast<int>(item.get_group_range(0));

  const auto* in_ptr = static_cast<const ElemBits*>(in_raw);
  auto* out_ptr = static_cast<ElemBits*>(out_raw);

  auto* slm_raw = static_cast<char*>(syclexp::get_work_group_scratch_memory());
  char* slm_data = sycl::address_space_cast<
                       sycl::access::address_space::local_space,
                       sycl::access::decorated::no>(slm_raw)
                       .get();
  auto* slm_table =
      reinterpret_cast<uint16_t*>(slm_data + slm_table_byte_offset);

  int tile_idx = static_cast<int>(item.get_group(0));
  im2col_detail::PrefetchBuffer<kMaxLoads> prefetch_buf;
  im2col_detail::TileDesc cur_tile =
      im2col_detail::decode_tile(params, tile_idx);
  if constexpr (kLoader != im2col_detail::LoaderKind::kGenericStrided) {
    im2col_detail::prefetch_tile_to_regs<kElemBytes, kLoader, kMaxLoads>(
        in_ptr, params, cur_tile, local_id, wg_size, prefetch_buf);
  }

  im2col_detail::init_slm_zero_and_offset_table<kElemBytes, kLoader>(
      params, local_id, wg_size, slm_data, slm_table);

  for (;;) {
    sycl::group_barrier(item.get_group());
    im2col_detail::store_tile_to_slm<kElemBytes, kLoader, kMaxLoads>(
        in_ptr, params, cur_tile, local_id, wg_size, slm_data, prefetch_buf);
    sycl::group_barrier(item.get_group());

    const int next_tile_idx = tile_idx + num_groups;
    const im2col_detail::TileDesc next_tile = im2col_detail::decode_tile(
        params, next_tile_idx < params.total_tiles ? next_tile_idx : tile_idx);
    if constexpr (kLoader != im2col_detail::LoaderKind::kGenericStrided) {
      if (next_tile_idx < params.total_tiles) {
        im2col_detail::prefetch_tile_to_regs<kElemBytes, kLoader, kMaxLoads>(
            in_ptr, params, next_tile, local_id, wg_size, prefetch_buf);
      }
    }

    if constexpr (kUseChannelVecGather) {
      im2col_detail::gather_channel_vec_to_output<kElemBytes>(
          out_ptr, params, cur_tile, local_id, wg_size, slm_data, slm_table);
    } else {
      im2col_detail::gather_tile_to_output<kElemBytes>(
          out_ptr, params, cur_tile, local_id, wg_size, slm_data, slm_table);
    }

    if (next_tile_idx >= params.total_tiles) {
      break;
    }
    tile_idx = next_tile_idx;
    cur_tile = next_tile;
  }
}

namespace {

template <
    int kElemBytes,
    im2col_detail::LoaderKind kLoader,
    int kMaxLoads,
    bool kUseChannelVecGather>
bool launch_im2col_tiled(
    const void* in_ptr,
    void* out_ptr,
    const im2col_detail::Im2ColTileParams& params,
    int64_t num_groups,
    int64_t wg_size,
    int64_t slm_table_offset,
    int64_t slm_total_bytes) {
  constexpr auto kfn = im2col_tiled_kernel_impl<
      kElemBytes,
      kLoader,
      kMaxLoads,
      kUseChannelVecGather>;
  if (static_cast<int64_t>(at::xpu::getKernelMaxWorkGroupSize<kfn>()) <
      wg_size) {
    return false;
  }
  sycl_kernel_submit<kfn>(
      num_groups * wg_size,
      wg_size,
      at::xpu::getCurrentSYCLQueue(),
      static_cast<int>(slm_total_bytes),
      in_ptr,
      out_ptr,
      params,
      static_cast<int>(slm_table_offset));
  return true;
}

bool try_im2col_fast_path(
    const at::Tensor& input,
    int64_t batch_size,
    int64_t batch_stride,
    int64_t channels,
    int64_t channel_stride,
    int64_t height,
    int64_t height_stride,
    int64_t width,
    int64_t width_stride,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t stride_h,
    int64_t stride_w,
    int64_t out_height,
    int64_t out_width,
    at::Tensor& out) {
  using im2col_detail::LoaderKind;
  using im2col_detail::round_up;

  const auto dtype = input.scalar_type();
  if (dtype != kFloat && dtype != kHalf && dtype != kBFloat16) {
    return false;
  }
  if (out.scalar_type() != dtype || !out.is_contiguous() ||
      out.is_alias_of(input)) {
    return false;
  }
  constexpr int64_t kMaxInt32 = std::numeric_limits<int32_t>::max();
  if (batch_size <= 0 || channels <= 0 || height <= 0 || width <= 0 ||
      out_height <= 0 || out_width <= 0 || kernel_h <= 0 || kernel_w <= 0 ||
      pad_h < 0 || pad_w < 0 || stride_h <= 0 || stride_w <= 0 ||
      dilation_h <= 0 || dilation_w <= 0) {
    return false;
  }
  if (channels > kMaxInt32 || height > kMaxInt32 || width > kMaxInt32 ||
      out_height > kMaxInt32 || out_width > kMaxInt32 || kernel_h > kMaxInt32 ||
      kernel_w > kMaxInt32 || pad_h > kMaxInt32 || pad_w > kMaxInt32 ||
      stride_h > kMaxInt32 || stride_w > kMaxInt32 || dilation_h > kMaxInt32 ||
      dilation_w > kMaxInt32) {
    return false;
  }
  if ((out_height - 1) > kMaxInt32 / stride_h ||
      (out_width - 1) > kMaxInt32 / stride_w ||
      (kernel_h - 1) > kMaxInt32 / dilation_h ||
      (kernel_w - 1) > kMaxInt32 / dilation_w) {
    return false;
  }
  const int64_t max_h_coord =
      (out_height - 1) * stride_h + (kernel_h - 1) * dilation_h;
  const int64_t max_w_coord =
      (out_width - 1) * stride_w + (kernel_w - 1) * dilation_w;
  if (max_h_coord > kMaxInt32 || max_w_coord > kMaxInt32) {
    return false;
  }
  if (height > kMaxInt32 / width || out_height > kMaxInt32 / out_width ||
      kernel_h > kMaxInt32 / kernel_w) {
    return false;
  }

  const int elem_bytes = static_cast<int>(input.element_size());
  const int64_t vec_elems = 16 / elem_bytes;
  const int64_t plane_size = height * width;
  const int64_t out_cols = out_height * out_width;
  const int64_t kernel_area = kernel_h * kernel_w;
  if (kernel_area > kMaxInt32 / out_cols) {
    return false;
  }
  const int64_t channel_out_elems = kernel_area * out_cols;
  if (channels > kMaxInt32 / channel_out_elems) {
    return false;
  }
  const uintptr_t in_addr = reinterpret_cast<uintptr_t>(input.const_data_ptr());
  const uintptr_t out_addr = reinterpret_cast<uintptr_t>(out.data_ptr());
  if (out_addr % 16 != 0 || channel_out_elems < 3 * vec_elems ||
      channels * channel_out_elems >= (int64_t(1) << 31)) {
    return false;
  }
  const int64_t abs_ch_stride = std::abs(channel_stride);
  const int64_t abs_h_stride = std::abs(height_stride);
  const int64_t abs_w_stride = std::abs(width_stride);
  if (abs_ch_stride > kMaxInt32 / channels ||
      abs_h_stride > kMaxInt32 / height || abs_w_stride > kMaxInt32 / width ||
      abs_ch_stride * channels + abs_h_stride * height + abs_w_stride * width >=
          (int64_t(1) << 31)) {
    return false;
  }

  // Classify input memory layout for vectorized zero-copy loading.
  LoaderKind loader = LoaderKind::kGenericStrided;
  int64_t pixel_stride = 0;
  const bool batch_aligned_16b = in_addr % 16 == 0 &&
      (batch_size == 1 || (batch_stride * elem_bytes) % 16 == 0);
  if (channels > 1 && channel_stride == 1 && channels % vec_elems == 0 &&
      batch_aligned_16b) {
    pixel_stride =
        width > 1 ? width_stride : (height > 1 ? height_stride : channels);
    if (pixel_stride > 0 && pixel_stride <= kMaxInt32 &&
        (height == 1 || height_stride == width * pixel_stride) &&
        (pixel_stride * elem_bytes) % 16 == 0) {
      loader = LoaderKind::kChannelsLastVec;
    }
  }
  if (loader == LoaderKind::kGenericStrided &&
      (width == 1 || width_stride == 1) &&
      (height == 1 || height_stride == width) && plane_size % vec_elems == 0 &&
      batch_aligned_16b &&
      (channels == 1 || (channel_stride * elem_bytes) % 16 == 0)) {
    loader = LoaderKind::kPlaneVec;
  }

  const bool is_pixel_major = (loader == LoaderKind::kChannelsLastVec);
  const int64_t padded_plane_size = round_up(plane_size + 1, vec_elems);
  int64_t gcd_val = 1;
  while (gcd_val < vec_elems && channel_out_elems % (2 * gcd_val) == 0) {
    gcd_val *= 2;
  }
  const int64_t num_phase_rows = vec_elems / gcd_val;
  int phase_gcd_shift = 0;
  while ((int64_t(1) << phase_gcd_shift) < gcd_val) {
    ++phase_gcd_shift;
  }
  const int64_t table_row_stride =
      round_up(channel_out_elems + 2 * vec_elems, vec_elems);
  const int64_t table_bytes = num_phase_rows * table_row_stride * 2;
  const int64_t ch_unit = is_pixel_major ? vec_elems : 1;
  const int64_t bytes_per_channel =
      (is_pixel_major ? plane_size + 1 : padded_plane_size) * elem_bytes;

  // Query hardware topology from the current XPU device (matches
  // TransposeKernel / GroupNormKernels) so concurrency and SLM budgets scale
  // accurately across Xe-HPG, Xe-HPC, Xe2, and newer architectures.
  const int64_t num_xe_cores = std::max<int64_t>(
      1, static_cast<int64_t>(at::xpu::getDeviceXeCoreCount()));
  const int64_t dev_slm_bytes =
      static_cast<int64_t>(at::xpu::getDeviceLocalMemSize());
  const auto* dev_prop = at::xpu::getCurrentDeviceProperties();
  const int64_t slots_per_core = std::max<int64_t>(
      1,
      static_cast<int64_t>(at::xpu::getDeviceEUCountPerXeCore()) *
          static_cast<int64_t>(dev_prop->gpu_hw_threads_per_eu));
  constexpr int64_t kSubgroupSize = 16;

  auto calc_wgs_per_core = [&](int64_t wg_sz, int64_t slm_cap) -> int64_t {
    const int64_t by_slots =
        std::max<int64_t>(1, slots_per_core / (wg_sz / kSubgroupSize));
    const int64_t by_slm =
        slm_cap > 0 ? std::max<int64_t>(1, dev_slm_bytes / slm_cap) : by_slots;
    return std::min(by_slots, by_slm);
  };

  int64_t slm_budget = std::min<int64_t>(32768, dev_slm_bytes);
  int64_t wg_size = 256;
  int64_t wgs_per_core = calc_wgs_per_core(wg_size, slm_budget);
  int64_t max_ch_per_tile = slm_budget > table_bytes
      ? (slm_budget - table_bytes) / bytes_per_channel / ch_unit * ch_unit
      : 0;
  if (max_ch_per_tile < ch_unit && dev_slm_bytes > slm_budget) {
    slm_budget = std::min<int64_t>(65536, dev_slm_bytes);
    wg_size = 512;
    wgs_per_core = calc_wgs_per_core(wg_size, slm_budget);
    max_ch_per_tile = slm_budget > table_bytes
        ? (slm_budget - table_bytes) / bytes_per_channel / ch_unit * ch_unit
        : 0;
  }
  if (max_ch_per_tile < ch_unit) {
    return false;
  }
  max_ch_per_tile = std::min(max_ch_per_tile, round_up(channels, ch_unit));

  // Balance wave count against per-tile synchronization/setup overhead.
  // Expressed per Xe-core (calibrated on Arc Pro B60: 34 KB/Xe-core, equivalent
  // to ~1.7 us barrier/setup latency at ~20 GB/s/Xe-core) so per-WG overhead
  // scales linearly with Xe-core count rather than shrinking on larger GPUs.
  constexpr double kTileOverheadBytesPerXeCore = 34000.0;
  const int64_t max_resident_wgs = num_xe_cores * wgs_per_core;
  const double tile_ovh = kTileOverheadBytesPerXeCore /
      static_cast<double>(wgs_per_core) /
      static_cast<double>((plane_size + channel_out_elems) * elem_bytes);
  const int64_t min_blocks = (channels + max_ch_per_tile - 1) / max_ch_per_tile;
  const int64_t min_blocks_to_fill = batch_size >= max_resident_wgs
      ? 1
      : (max_resident_wgs + batch_size - 1) / batch_size;
  const int64_t max_blocks = std::min(
      std::max(4 * min_blocks, min_blocks_to_fill),
      (channels + ch_unit - 1) / ch_unit);
  int64_t best_ch_per_tile = max_ch_per_tile;
  int64_t best_num_blocks = min_blocks;
  double best_cost = 1e300;
  for (int64_t nb = min_blocks; nb <= max_blocks; ++nb) {
    const int64_t cb = round_up((channels + nb - 1) / nb, ch_unit);
    const int64_t nbe = (channels + cb - 1) / cb;
    const int64_t waves =
        (batch_size * nbe + max_resident_wgs - 1) / max_resident_wgs;
    const double cost =
        static_cast<double>(waves) * (static_cast<double>(cb) + tile_ovh);
    if (cost < best_cost) {
      best_cost = cost;
      best_ch_per_tile = cb;
      best_num_blocks = nbe;
    }
  }
  const int64_t total_tiles = batch_size * best_num_blocks;
  if (total_tiles >= (int64_t(1) << 31)) {
    return false;
  }

  const int64_t slm_pixel_bytes =
      is_pixel_major ? best_ch_per_tile * elem_bytes : elem_bytes;
  const int64_t slm_channel_bytes =
      is_pixel_major ? elem_bytes : padded_plane_size * elem_bytes;
  const int64_t slm_data_bytes = is_pixel_major
      ? (plane_size + 1) * best_ch_per_tile * elem_bytes
      : round_up(best_ch_per_tile * padded_plane_size, vec_elems) * elem_bytes;
  if (plane_size * slm_pixel_bytes +
          (best_ch_per_tile > 1 ? slm_channel_bytes : 0) >
      65535) {
    return false;
  }
  const int64_t slm_table_offset = round_up(slm_data_bytes, 16);
  const int64_t slm_total_bytes = slm_table_offset + table_bytes;
  if (slm_total_bytes > dev_slm_bytes) {
    return false;
  }

  im2col_detail::Im2ColTileParams params{};
  params.batch_stride = batch_stride;
  params.channel_stride = channel_stride;
  params.height_stride = height_stride;
  params.width_stride = width_stride;
  params.pixel_stride = static_cast<int>(pixel_stride);
  params.channels = static_cast<int>(channels);
  params.height = static_cast<int>(height);
  params.width = static_cast<int>(width);
  params.plane_size = static_cast<int>(plane_size);
  params.padded_plane_size = static_cast<int>(padded_plane_size);
  params.out_cols = static_cast<int>(out_cols);
  params.out_width = static_cast<int>(out_width);
  params.kernel_width = static_cast<int>(kernel_w);
  params.kernel_area = static_cast<int>(kernel_area);
  params.channel_out_elems = static_cast<int>(channel_out_elems);
  params.pad_h = static_cast<int>(pad_h);
  params.pad_w = static_cast<int>(pad_w);
  params.stride_h = static_cast<int>(stride_h);
  params.stride_w = static_cast<int>(stride_w);
  params.dilation_h = static_cast<int>(dilation_h);
  params.dilation_w = static_cast<int>(dilation_w);
  params.channels_per_tile = static_cast<int>(best_ch_per_tile);
  params.tiles_per_image = static_cast<int>(best_num_blocks);
  params.total_tiles = static_cast<int>(total_tiles);
  params.table_row_stride = static_cast<int>(table_row_stride);
  params.num_phase_rows = static_cast<int>(num_phase_rows);
  params.phase_gcd_shift = phase_gcd_shift;
  params.slm_pixel_bytes = static_cast<int>(slm_pixel_bytes);
  params.slm_channel_bytes = static_cast<int>(slm_channel_bytes);
  params.gather_step_channels =
      static_cast<int>((wg_size * vec_elems) / channel_out_elems);
  params.gather_step_offset =
      static_cast<int>((wg_size * vec_elems) % channel_out_elems);
  params.plane_step_channels =
      static_cast<int>((wg_size * vec_elems) / plane_size);
  params.plane_step_pixels =
      static_cast<int>((wg_size * vec_elems) % plane_size);
  params.loads_per_item = static_cast<int>(
      (best_ch_per_tile * plane_size / vec_elems + wg_size - 1) / wg_size);
  if (params.loads_per_item > 8) {
    return false;
  }

  const int64_t num_groups = std::min(total_tiles, max_resident_wgs);
  const void* in_ptr = input.const_data_ptr();
  void* out_ptr = out.data_ptr();
  const bool small_prefetch = params.loads_per_item <= 4;
  const bool use_cvec = is_pixel_major && (channel_out_elems % vec_elems == 0);

  auto dispatch_for_elem_bytes = [&](auto elem_tag) -> bool {
    constexpr int kE = decltype(elem_tag)::value;
    if (loader == LoaderKind::kChannelsLastVec) {
      if (use_cvec && small_prefetch) {
        return launch_im2col_tiled<kE, LoaderKind::kChannelsLastVec, 4, true>(
            in_ptr,
            out_ptr,
            params,
            num_groups,
            wg_size,
            slm_table_offset,
            slm_total_bytes);
      }
      if (use_cvec) {
        return launch_im2col_tiled<kE, LoaderKind::kChannelsLastVec, 8, true>(
            in_ptr,
            out_ptr,
            params,
            num_groups,
            wg_size,
            slm_table_offset,
            slm_total_bytes);
      }
      if (small_prefetch) {
        return launch_im2col_tiled<kE, LoaderKind::kChannelsLastVec, 4, false>(
            in_ptr,
            out_ptr,
            params,
            num_groups,
            wg_size,
            slm_table_offset,
            slm_total_bytes);
      }
      return launch_im2col_tiled<kE, LoaderKind::kChannelsLastVec, 8, false>(
          in_ptr,
          out_ptr,
          params,
          num_groups,
          wg_size,
          slm_table_offset,
          slm_total_bytes);
    }
    if (loader == LoaderKind::kPlaneVec) {
      if (small_prefetch) {
        return launch_im2col_tiled<kE, LoaderKind::kPlaneVec, 4, false>(
            in_ptr,
            out_ptr,
            params,
            num_groups,
            wg_size,
            slm_table_offset,
            slm_total_bytes);
      }
      return launch_im2col_tiled<kE, LoaderKind::kPlaneVec, 8, false>(
          in_ptr,
          out_ptr,
          params,
          num_groups,
          wg_size,
          slm_table_offset,
          slm_total_bytes);
    }
    return launch_im2col_tiled<kE, LoaderKind::kGenericStrided, 1, false>(
        in_ptr,
        out_ptr,
        params,
        num_groups,
        wg_size,
        slm_table_offset,
        slm_total_bytes);
  };

  if (elem_bytes == 2) {
    return dispatch_for_elem_bytes(std::integral_constant<int, 2>{});
  }
  return dispatch_for_elem_bytes(std::integral_constant<int, 4>{});
}

} // namespace

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

void im2col_kernel(
    Tensor& output,
    const Tensor& input_,
    IntArrayRef kernel_size,
    IntArrayRef dilation,
    IntArrayRef padding,
    IntArrayRef stride) {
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

  auto kernel_height = kernel_size[0];
  auto kernel_width = kernel_size[1];
  auto dilation_height = dilation[0];
  auto dilation_width = dilation[1];
  auto pad_height = padding[0];
  auto pad_width = padding[1];
  auto stride_height = stride[0];
  auto stride_width = stride[1];

  im2col_shape_check(
      input_,
      Tensor(),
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
  if (input.dim() == 3) {
    batched_input = false;
    input = input.view({1, input.size(0), input.size(1), input.size(2)});
  }

  auto batch_size = input.size(0);
  auto n_input_plane = input.size(1);
  auto input_height = input.size(2);
  auto input_width = input.size(3);

  auto output_height = (input_height + 2 * pad_height -
                        (dilation_height * (kernel_height - 1) + 1)) /
          stride_height +
      1;
  auto output_width = (input_width + 2 * pad_width -
                       (dilation_width * (kernel_width - 1) + 1)) /
          stride_width +
      1;
  auto n_output_plane = n_input_plane * kernel_width * kernel_height;
  auto output_length = output_height * output_width;

  output.resize_({batch_size, n_output_plane, output_length});

  // Try fast path (single launch, SLM-staged, no contiguous() copy).
  if (try_im2col_fast_path(
          input,
          batch_size,
          input.stride(0),
          n_input_plane,
          input.stride(1),
          input_height,
          input.stride(2),
          input_width,
          input.stride(3),
          kernel_height,
          kernel_width,
          dilation_height,
          dilation_width,
          pad_height,
          pad_width,
          stride_height,
          stride_width,
          output_height,
          output_width,
          output)) {
    if (!batched_input) {
      output.resize_({n_output_plane, output_length});
    }
    return;
  }

  // Fallback: per-image launch with contiguous input copy.
  Tensor input_contig = input.contiguous();
  AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND3(
      kHalf, kBFloat16, kBool, input.scalar_type(), "im2col_xpu", [&] {
        Tensor input_n;
        Tensor output_n;
        for (int64_t elt = 0; elt < batch_size; elt++) {
          input_n = input_contig.select(0, elt);
          output_n = output.select(0, elt);
          im2col_per_image_launch<scalar_t>(
              input_n.const_data_ptr<scalar_t>(),
              n_input_plane,
              input_height,
              input_width,
              output_height,
              output_width,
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
          output.resize_({n_output_plane, output_length});
        }
      });
}

} // namespace at::native::xpu
