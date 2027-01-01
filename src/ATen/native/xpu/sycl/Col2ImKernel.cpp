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

#include <algorithm>
#include <cstdint>
#include <limits>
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
