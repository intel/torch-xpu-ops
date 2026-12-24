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

#include <algorithm>

namespace at::native::xpu {

// ---------------------------------------------------------------------------
// Per-image kernel parameterized by IndexT (uint32_t uses fast IntDivider,
// int64_t serves as the 64-bit fallback for out-of-range shapes)
// ---------------------------------------------------------------------------

template <typename T, typename IndexT>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void col2im_ff_kernel(
    const T* in_data,
    const IndexT total_threads,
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
  const IndexT c_im = h_dm.div;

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

  using opmath_t = at::opmath_type<T>;
  opmath_t val = static_cast<opmath_t>(0);
  for (IndexT h_col = h_col_start; h_col < h_col_end; ++h_col) {
    const auto hk_dm = div_dilation_h.divmod(h_im - h_col * stride_h);
    if (hk_dm.mod == static_cast<IndexT>(0)) {
      for (IndexT w_col = w_col_start; w_col < w_col_end; ++w_col) {
        const auto wk_dm = div_dilation_w.divmod(w_im - w_col * stride_w);
        if (wk_dm.mod == static_cast<IndexT>(0)) {
          const size_t data_col_index =
              (((static_cast<size_t>(c_im) * kernel_h + hk_dm.div) * kernel_w +
                wk_dm.div) *
                   output_height +
               h_col) *
                  output_width +
              w_col;
          val += static_cast<opmath_t>(in_data[data_col_index]);
        }
      }
    }
  }
  out_data[id] = static_cast<T>(val);
}

inline bool can_use_32bit_dividers(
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
  if (channels <= 0 || height <= 0 || width <= 0 || output_height <= 0 ||
      output_width <= 0 || kernel_h <= 0 || kernel_w <= 0 || stride_h <= 0 ||
      stride_w <= 0 || dilation_h <= 0 || dilation_w <= 0 || pad_h < 0 ||
      pad_w < 0) {
    return false;
  }
  if (channels > kMaxInt || height > kMaxInt || width > kMaxInt ||
      output_height > kMaxInt || output_width > kMaxInt || kernel_h > kMaxInt ||
      kernel_w > kMaxInt || pad_h > kMaxInt || pad_w > kMaxInt ||
      stride_h > kMaxInt || stride_w > kMaxInt || dilation_h > kMaxInt ||
      dilation_w > kMaxInt) {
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
  if (channels > kMaxInt / kernel_h) {
    return false;
  }
  if (height > ((int64_t(1) << 31) - 1) / width ||
      channels > ((int64_t(1) << 31) - 1) / (height * width)) {
    return false;
  }
  return true;
}

template <typename T, typename IndexT>
static void launch_col2im_ff(
    const T* data_col,
    const int64_t total_threads,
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
  const int64_t local_range =
      at::xpu::getKernelMaxWorkGroupSize<col2im_ff_kernel<T, IndexT>>();
  const int64_t global_range =
      ((total_threads + local_range - 1) / local_range) * local_range;
  const int64_t kernel_extent_h = (kernel_h - 1) * dilation_h + 1;
  const int64_t kernel_extent_w = (kernel_w - 1) * dilation_w + 1;
  sycl_kernel_submit<col2im_ff_kernel<T, IndexT>>(
      ::sycl::range<1>(global_range),
      ::sycl::range<1>(local_range),
      at::xpu::getCurrentXPUStream(),
      0,
      data_col,
      static_cast<IndexT>(total_threads),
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
      Divider(static_cast<IndexT>(stride_h)),
      Divider(static_cast<IndexT>(stride_w)),
      Divider(static_cast<IndexT>(dilation_h)),
      Divider(static_cast<IndexT>(dilation_w)),
      data_im);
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
  const int64_t total_threads = channels * width * height;
  if (can_use_32bit_dividers(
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
    launch_col2im_ff<T, uint32_t>(
        data_col,
        total_threads,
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
    launch_col2im_ff<T, int64_t>(
        data_col,
        total_threads,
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
}

// ---------------------------------------------------------------------------
// Fast path: single-launch batched gather with 32-bit IntDivider index math
// supporting contiguous [N, CK, L] and direct permuted [N, L, CK] inputs
// ---------------------------------------------------------------------------

using U32Divider = at::detail::IntDivider<uint32_t>;

template <typename T>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void col2im_batched_kernel(
    const T* in_data,
    const uint32_t total_out,
    const uint32_t channels,
    const uint32_t col_height,
    const uint32_t col_width,
    const uint32_t kernel_h,
    const uint32_t kernel_w,
    const uint32_t pad_h,
    const uint32_t pad_w,
    const uint32_t stride_h,
    const uint32_t stride_w,
    const U32Divider div_image_size,
    const U32Divider div_plane_size,
    const U32Divider div_width,
    const U32Divider div_stride_h,
    const U32Divider div_stride_w,
    const bool is_permuted,
    T* out_data) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  const uint32_t id = static_cast<uint32_t>(item.get_global_id(0));
  if (id >= total_out) {
    return;
  }

  const auto b_dm = div_image_size.divmod(id);
  const uint32_t batch_idx = b_dm.div;
  const auto c_dm = div_plane_size.divmod(b_dm.mod);
  const uint32_t c_im = c_dm.div;
  const auto hw_dm = div_width.divmod(c_dm.mod);
  const uint32_t h_im = hw_dm.div + pad_h;
  const uint32_t w_im = hw_dm.mod + pad_w;

  const uint32_t w_col_start =
      (w_im < kernel_w) ? 0u : div_stride_w.div(w_im - kernel_w) + 1u;
  const uint32_t w_col_end = std::min(div_stride_w.div(w_im) + 1u, col_width);
  const uint32_t h_col_start =
      (h_im < kernel_h) ? 0u : div_stride_h.div(h_im - kernel_h) + 1u;
  const uint32_t h_col_end = std::min(div_stride_h.div(h_im) + 1u, col_height);

  const uint32_t num_blocks = col_height * col_width;
  const uint32_t col_channels = channels * kernel_h * kernel_w;
  const T* batch_in = in_data +
      static_cast<size_t>(batch_idx) * static_cast<size_t>(col_channels) *
          static_cast<size_t>(num_blocks);

  using opmath_t = at::opmath_type<T>;
  opmath_t val = static_cast<opmath_t>(0);
  for (uint32_t h_col = h_col_start; h_col < h_col_end; ++h_col) {
    const uint32_t h_k = h_im - h_col * stride_h;
    for (uint32_t w_col = w_col_start; w_col < w_col_end; ++w_col) {
      const uint32_t w_k = w_im - w_col * stride_w;
      const uint32_t ck_idx = (c_im * kernel_h + h_k) * kernel_w + w_k;
      const uint32_t block_idx = h_col * col_width + w_col;
      const size_t in_idx = is_permuted
          ? (static_cast<size_t>(block_idx) * col_channels + ck_idx)
          : (static_cast<size_t>(ck_idx) * num_blocks + block_idx);
      val += static_cast<opmath_t>(batch_in[in_idx]);
    }
  }
  out_data[id] = static_cast<T>(val);
}

namespace {

template <typename T>
void launch_col2im_batched(
    const T* data_col,
    int64_t batch_size,
    int64_t channels,
    int64_t height,
    int64_t width,
    int64_t col_height,
    int64_t col_width,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t stride_h,
    int64_t stride_w,
    bool is_permuted,
    T* data_im) {
  const int64_t total_threads = batch_size * channels * height * width;
  const int64_t local_range =
      at::xpu::getKernelMaxWorkGroupSize<col2im_batched_kernel<T>>();
  const int64_t global_range =
      ((total_threads + local_range - 1) / local_range) * local_range;
  const U32Divider div_image_size(
      static_cast<uint32_t>(channels * height * width));
  const U32Divider div_plane_size(static_cast<uint32_t>(height * width));
  const U32Divider div_width(static_cast<uint32_t>(width));
  const U32Divider div_stride_h(static_cast<uint32_t>(stride_h));
  const U32Divider div_stride_w(static_cast<uint32_t>(stride_w));
  sycl_kernel_submit<col2im_batched_kernel<T>>(
      ::sycl::range<1>(global_range),
      ::sycl::range<1>(local_range),
      at::xpu::getCurrentXPUStream(),
      0,
      data_col,
      static_cast<uint32_t>(total_threads),
      static_cast<uint32_t>(channels),
      static_cast<uint32_t>(col_height),
      static_cast<uint32_t>(col_width),
      static_cast<uint32_t>(kernel_h),
      static_cast<uint32_t>(kernel_w),
      static_cast<uint32_t>(pad_h),
      static_cast<uint32_t>(pad_w),
      static_cast<uint32_t>(stride_h),
      static_cast<uint32_t>(stride_w),
      div_image_size,
      div_plane_size,
      div_width,
      div_stride_h,
      div_stride_w,
      is_permuted,
      data_im);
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

  bool is_permuted = false;
  if (input.is_contiguous()) {
    is_permuted = false;
  } else if (input.transpose(1, 2).is_contiguous()) {
    is_permuted = true;
  } else {
    return false;
  }

  const int64_t batch_size = input.size(0);
  const int64_t col_channels = input.size(1);
  const int64_t num_blocks = input.size(2);
  const int64_t kernel_area = kernel_h * kernel_w;
  if (batch_size <= 0 || col_channels <= 0 || num_blocks <= 0 ||
      kernel_area <= 0 || batch_size > kMaxInt || col_channels > kMaxInt ||
      num_blocks > kMaxInt || col_channels % kernel_area != 0) {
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
  if (output.numel() != batch_size * channels * out_height * out_width ||
      input.numel() >= (int64_t(1) << 31) ||
      output.numel() >= (int64_t(1) << 31)) {
    return false;
  }

  if (dtype == at::kHalf) {
    launch_col2im_batched<c10::Half>(
        input.const_data_ptr<c10::Half>(),
        batch_size,
        channels,
        out_height,
        out_width,
        col_height,
        col_width,
        kernel_h,
        kernel_w,
        pad_h,
        pad_w,
        stride_h,
        stride_w,
        is_permuted,
        output.data_ptr<c10::Half>());
    return true;
  }
  if (dtype == at::kBFloat16) {
    launch_col2im_batched<c10::BFloat16>(
        input.const_data_ptr<c10::BFloat16>(),
        batch_size,
        channels,
        out_height,
        out_width,
        col_height,
        col_width,
        kernel_h,
        kernel_w,
        pad_h,
        pad_w,
        stride_h,
        stride_w,
        is_permuted,
        output.data_ptr<c10::BFloat16>());
    return true;
  }
  launch_col2im_batched<float>(
      input.const_data_ptr<float>(),
      batch_size,
      channels,
      out_height,
      out_width,
      col_height,
      col_width,
      kernel_h,
      kernel_w,
      pad_h,
      pad_w,
      stride_h,
      stride_w,
      is_permuted,
      output.data_ptr<float>());
  return true;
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
  // Snapshot aliased input (e.g. out=self with transposed strides) before
  // unsqueeze()/output.resize_() can overwrite its strides or storage.
  Tensor input = output.is_alias_of(input_)
      ? input_.clone(at::MemoryFormat::Contiguous)
      : input_;
  if (input.dim() == 2) {
    batched_input = false;
    input = input.unsqueeze(0);
  }

  auto batch_size = input.size(0);
  auto n_input_plane = input.size(1);
  auto n_output_plane = n_input_plane / (kernel_width * kernel_height);

  output.resize_({batch_size, n_output_plane, output_height, output_width});

  // Try fast path (single launch, no contiguous() copy for permuted inputs).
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
