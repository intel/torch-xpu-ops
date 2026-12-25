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

  bool is_permuted = false;
  if (!input.is_contiguous()) {
    if (input.stride(1) == 1 && input.stride(2) == n_input_plane &&
        (batch_size == 1 || input.stride(0) == n_input_plane * num_blocks)) {
      is_permuted = true;
    } else {
      input = input.contiguous();
    }
  }

  output.resize_({batch_size, n_output_plane, output_height, output_width});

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
