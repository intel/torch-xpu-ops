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
#include <ATen/xpu/XPUContext.h>
#include <comm/SYCLContext.h>
#include <comm/SYCLHelpers.h>

#include <ATen/native/xpu/sycl/Col2ImKernel.h>

namespace at::native::xpu {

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

  using acc_t = at::acc_type_device<T, at::kXPU>;
  acc_t val = static_cast<acc_t>(0);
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
        val += static_cast<acc_t>(in_ptr[data_col_index]);
      }
    }
  }
  out_ptr[id] = static_cast<T>(val);
}

template <typename T>
static void col2im_kernel(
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
  auto total_threads = channels * width * height;

  auto in_data = data_col;
  auto out_data = data_im;

  int64_t local_range =
      at::xpu::getKernelMaxWorkGroupSize<col2im_ff_kernel<T>>();
  int64_t global_range =
      ((total_threads + local_range - 1) / local_range) * local_range;

  sycl_kernel_submit<col2im_ff_kernel<T>>(
      ::sycl::range<1>(global_range),
      ::sycl::range<1>(local_range),
      at::xpu::getCurrentXPUStream(),
      0,
      in_data,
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
      out_data);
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

  // Snapshot aliased input (e.g. contiguous out=self whose output grows on
  // resize_()) before output.resize_() can overwrite its storage.
  Tensor input = output.is_alias_of(input_)
      ? input_.clone(at::MemoryFormat::Contiguous)
      : input_.contiguous();

  bool batched_input = true;
  if (input.dim() == 2) {
    batched_input = false;
    input = input.view({1, input.size(0), input.size(1)});
  }

  auto batch_size = input.size(0);
  auto n_input_plane = input.size(1);
  auto n_output_plane = n_input_plane / (kernel_width * kernel_height);

  output.resize_({batch_size, n_output_plane, output_height, output_width});

  AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND3(
      at::ScalarType::BFloat16,
      at::ScalarType::Half,
      at::ScalarType::Bool,
      input.scalar_type(),
      "col2im_xpu",
      [&] {
        Tensor input_n = Tensor();
        Tensor output_n = Tensor();

        auto height_col = (output_height + 2 * pad_height -
                           (dilation_height * (kernel_height - 1) + 1)) /
                stride_height +
            1;
        auto width_col = (output_width + 2 * pad_width -
                          (dilation_width * (kernel_width - 1) + 1)) /
                stride_width +
            1;

        for (int64_t elt = 0; elt < batch_size; elt++) {
          input_n = input.select(0, elt);
          output_n = output.select(0, elt);

          col2im_kernel<scalar_t>(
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
