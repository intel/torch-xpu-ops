/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#define TORCH_ASSERT_ONLY_METHOD_OPERATORS

#include <ATen/AccumulateType.h>
#include <ATen/Dispatch.h>
#include <ATen/core/Tensor.h>
#include <ATen/native/xpu/sycl/LaunchUtils.h>
#include <ATen/native/xpu/sycl/MemoryAccessUtils.h>
#include <ATen/native/xpu/sycl/UpSampleNearest2dKernels.h>
#include <ATen/ops/empty.h>
#include <ATen/xpu/XPUContext.h>
#include <comm/Macros.h>
#include <comm/SYCLContext.h>
#include <comm/SYCLHelpers.h>

namespace at::native {
namespace xpu {

template <typename scalar_t, typename accscalar_t, typename index_bw_op_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void upsample_nearest2d_backward_kernel(
    const scalar_t* grad_o,
    size_t dim_b,
    size_t dim_c,
    size_t src_dim_h,
    size_t src_dim_w,
    size_t dst_dim_h,
    size_t dst_dim_w,
    scalar_t* grad_i,
    float height_scale,
    float width_scale,
    index_bw_op_t index_bw_op) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  int dst_idx = item.get_global_linear_id();
  if (dst_idx >= dim_c * dst_dim_h * dst_dim_w)
    return;

  int dst_c_stride = dst_dim_h * dst_dim_w;
  int src_c_stride = src_dim_h * src_dim_w;

  int c = (dst_idx / (dst_c_stride)) % dim_c;

  int dst_y = (dst_idx / dst_dim_w) % dst_dim_h;
  // note that we do not want to clamp src_y to src_dim_y, since we might
  // intentionally want to skip in case of scale_factor < 1.0
  int src_y = index_bw_op(height_scale, dst_y, src_dim_h);
  int src_y_up = index_bw_op(height_scale, dst_y + 1, src_dim_h);

  int dst_x = dst_idx % dst_dim_w;
  // note that we do not want to clamp src_x to src_dim_w, since we might
  // intentionally want to skip in case of scale_factor < 1.0
  int src_x = index_bw_op(width_scale, dst_x, src_dim_w);
  int src_x_up = index_bw_op(width_scale, dst_x + 1, src_dim_w);

  for (int b = 0; b < dim_b; b++) {
    accscalar_t grad = 0;
    for (int y = src_y; y < src_y_up; y++) {
      for (int x = src_x; x < src_x_up; x++) {
        int src_idx =
            b * dim_c * src_c_stride + c * src_c_stride + y * src_dim_w + x;
        grad += grad_o[src_idx];
      }
    }
    grad_i[dst_idx] = grad;
    dst_idx += dim_c * dst_c_stride;
  }
}

template <typename scalar_t, typename accscalar_t, typename index_bw_op_t>
void upsample_nearest2d_backward_frame(
    size_t n,
    const scalar_t* grad_o,
    size_t dim_b,
    size_t dim_c,
    size_t src_dim_h,
    size_t src_dim_w,
    size_t dst_dim_h,
    size_t dst_dim_w,
    scalar_t* grad_i,
    float height_scale,
    float width_scale,
    index_bw_op_t index_bw_op) {
  int64_t work_group_size = at::xpu::getDeviceMaxSubGroupSize() *
      at::xpu::getDeviceEUCountPerXeCore();
  int64_t global_range =
      (n + work_group_size - 1) / work_group_size * work_group_size;
  sycl_kernel_submit<
      upsample_nearest2d_backward_kernel<scalar_t, accscalar_t, index_bw_op_t>>(
      global_range,
      work_group_size,
      at::xpu::getCurrentXPUStream(),
      0,
      grad_o,
      dim_b,
      dim_c,
      src_dim_h,
      src_dim_w,
      dst_dim_h,
      dst_dim_w,
      grad_i,
      height_scale,
      width_scale,
      index_bw_op);
}

template <typename scalar_t, typename accscalar_t, typename index_bw_op_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void upsample_nearest2d_backward_channels_last_kernel(
    const scalar_t* go,
    scalar_t* gi,
    const size_t height1,
    const size_t width1,
    const size_t height2,
    const size_t width2,
    const size_t channels,
    const float height_scale,
    const float width_scale,
    const size_t gi_numel,
    index_bw_op_t index_bw_op) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  int index = item.get_global_linear_id();

  if (index < gi_numel) {
    const int c = index % channels;
    const int w2 = (index / channels) % width2;
    const int h2 = (index / channels / width2) % height2;
    const int n = index / channels / width2 / height2;

    int h1 = index_bw_op(height_scale, h2, height1);
    int h1_up = index_bw_op(height_scale, h2 + 1, height1);

    int w1 = index_bw_op(width_scale, w2, width1);
    int w1_up = index_bw_op(width_scale, w2 + 1, width1);

    accscalar_t grad = 0;
    for (int ih = h1; ih < h1_up; ih++) {
      for (int iw = w1; iw < w1_up; iw++) {
        grad += go[idx_cl<size_t>(n, ih, iw, c, height1, width1, channels)];
      }
    }
    gi[index] = static_cast<scalar_t>(grad);
  }
}

template <typename scalar_t, typename accscalar_t, typename index_bw_op_t>
void upsample_nearest2d_backward_channels_last_frame(
    const scalar_t* go,
    scalar_t* gi,
    const size_t height1,
    const size_t width1,
    const size_t height2,
    const size_t width2,
    const size_t channels,
    const float height_scale,
    const float width_scale,
    const size_t gi_numel,
    index_bw_op_t index_bw_op) {
  int64_t work_group_size = at::xpu::getDeviceMaxSubGroupSize() *
      at::xpu::getDeviceEUCountPerXeCore();
  int64_t global_range =
      (gi_numel + work_group_size - 1) / work_group_size * work_group_size;
  sycl_kernel_submit<upsample_nearest2d_backward_channels_last_kernel<
      scalar_t,
      accscalar_t,
      index_bw_op_t>>(
      global_range,
      work_group_size,
      at::xpu::getCurrentXPUStream(),
      0,
      go,
      gi,
      height1,
      width1,
      height2,
      width2,
      channels,
      height_scale,
      width_scale,
      gi_numel,
      index_bw_op);
}

void upsample_nearest2d_backward_kernel(
    const Tensor& grad_input,
    const Tensor& grad_output_,
    IntArrayRef output_size,
    IntArrayRef input_size,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    bool is_exact) {
  TensorArg grad_input_arg{grad_input, "grad_input", 1};
  TensorArg grad_output_arg{grad_output_, "grad_output_", 2};
  checkAllSameGPU(__func__, {grad_input_arg, grad_output_arg});
  if (grad_input.numel() == 0) {
    return;
  }

  int output_height = output_size[0];
  int output_width = output_size[1];

  int nbatch = input_size[0];
  int channels = input_size[1];
  int input_height = input_size[2];
  int input_width = input_size[3];

  const float height_scale = compute_scales_value_backwards<float>(
      scales_h, output_height, input_height);
  const float width_scale = compute_scales_value_backwards<float>(
      scales_w, output_width, input_width);

  auto memory_format = grad_output_.suggest_memory_format();

  if (grad_output_.sizes() == grad_input.sizes()) {
    grad_input.copy_(grad_output_);
    return;
  }

  if (memory_format == at::MemoryFormat::ChannelsLast && channels >= 4 &&
      grad_input.is_contiguous(memory_format)) {
    Tensor grad_output =
        grad_output_.contiguous(at::MemoryFormat::ChannelsLast);

    TORCH_CHECK(
        grad_input.numel() < std::numeric_limits<int>::max(),
        "upsample_nearest_channels_last only supports grad_input tensors with less than INT_MAX elements");
    TORCH_CHECK(
        grad_output.numel() < std::numeric_limits<int>::max(),
        "upsample_nearest_channels_last only supports grad_output tensors with less than INT_MAX elements");

    AT_DISPATCH_FLOATING_TYPES_AND3(
        ScalarType::BFloat16,
        ScalarType::Half,
        ScalarType::Byte,
        grad_output.scalar_type(),
        "upsample_nearest2d_backward_channels_last_xpu",
        [&] {
          using accscalar_t = acc_type_device<scalar_t, kXPU>;

          const scalar_t* go = grad_output.const_data_ptr<scalar_t>();
          scalar_t* gi = grad_input.mutable_data_ptr<scalar_t>();
          if (is_exact) {
            upsample_nearest2d_backward_channels_last_frame<
                scalar_t,
                accscalar_t>(
                go,
                gi,
                output_height,
                output_width,
                input_height,
                input_width,
                channels,
                height_scale,
                width_scale,
                grad_input.numel(),
                NearestExactBwIndexOp());
          } else {
            upsample_nearest2d_backward_channels_last_frame<
                scalar_t,
                accscalar_t>(
                go,
                gi,
                output_height,
                output_width,
                input_height,
                input_width,
                channels,
                height_scale,
                width_scale,
                grad_input.numel(),
                NearestBwIndexOp());
          }
        });
  } else {
    // This is needed for non-contiguous tensors.
    Tensor grad_input_c = grad_input.is_contiguous()
        ? grad_input
        : at::empty(grad_input.sizes(), grad_input.options());
    Tensor grad_output = grad_output_.contiguous();
    unsigned int n = grad_input.numel() / nbatch;

    // upsample_nearest2d meta call makes sure `nbatch != 0`
    AT_DISPATCH_FLOATING_TYPES_AND3(
        ScalarType::BFloat16,
        ScalarType::Half,
        ScalarType::Byte,
        grad_output.scalar_type(),
        "upsample_nearest2d_backward_xpu",
        [&] {
          using accscalar_t = acc_type_device<scalar_t, kXPU>;

          auto idata = grad_input_c.mutable_data_ptr<scalar_t>();
          auto odata = grad_output.const_data_ptr<scalar_t>();
          if (is_exact) {
            upsample_nearest2d_backward_frame<scalar_t, accscalar_t>(
                n,
                odata,
                nbatch,
                channels,
                output_height,
                output_width,
                input_height,
                input_width,
                idata,
                height_scale,
                width_scale,
                NearestExactBwIndexOp());

          } else {
            upsample_nearest2d_backward_frame<scalar_t, accscalar_t>(
                n,
                odata,
                nbatch,
                channels,
                output_height,
                output_width,
                input_height,
                input_width,
                idata,
                height_scale,
                width_scale,
                NearestBwIndexOp());
          }
        });

    if (!grad_input.is_contiguous()) {
      grad_input.copy_(grad_input_c);
    }
  }
}

template <typename scalar_t, typename index_op_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<3>))
void upsample_nearest2d_kernel(
    const scalar_t* idata,
    scalar_t* odata,
    const size_t nc,
    const size_t height1,
    const size_t width1,
    const size_t height2,
    const size_t width2,
    float height_scale,
    float width_scale,
    index_op_t index_op) {
  auto item = syclext::this_work_item::get_nd_item<3>();
  size_t nc_idx = item.get_global_id(0);
  int h2 = item.get_global_id(1);
  int w2 = item.get_global_id(2);

  if (w2 >= width2 || h2 >= height2) {
    return;
  }

  int nc_range = item.get_global_range(0);

  const size_t h1 =
      height1 == height2 ? h2 : index_op(height_scale, h2, height1);
  const size_t w1 = width1 == width2 ? w2 : index_op(width_scale, w2, width1);

  size_t src_index = (nc_idx * height1 + h1) * width1 + w1;
  size_t src_index_stride = nc_range * width1 * height1;
  size_t dst_index = (nc_idx * height2 + h2) * width2 + w2;
  size_t dst_index_stride = nc_range * width2 * height2;

  // iterating over
  while (nc_idx < nc) {
    odata[dst_index] = idata[src_index];
    dst_index += dst_index_stride;
    src_index += src_index_stride;
    nc_idx += nc_range;
  }
}

template <typename scalar_t, typename index_op_t>
void upsample_nearest2d_frame(
    const scalar_t* idata,
    scalar_t* odata,
    const size_t nc,
    const size_t height1, // input height
    const size_t width1,
    const size_t height2, // output height
    const size_t width2,
    float height_scale,
    float width_scale,
    index_op_t index_op) {
  int64_t work_group_size = at::xpu::getDeviceMaxSubGroupSize() *
      at::xpu::getDeviceEUCountPerXeCore();
  int local_x = std::min<int>(lastPow2(width2), work_group_size);
  int local_y = std::min<int>(lastPow2(height2), work_group_size / local_x);
  int local_z = std::min<int>(nc, work_group_size / local_x / local_y);

  int global_x = (width2 + local_x - 1) / local_x * local_x;
  int global_y = (height2 + local_y - 1) / local_y * local_y;
  int z_plane = local_z * 4;
  int global_z = (nc + z_plane - 1) / z_plane * z_plane;

  sycl_kernel_submit<upsample_nearest2d_kernel<scalar_t, index_op_t>>(
      sycl::range<3>(global_z, global_y, global_x),
      sycl::range<3>(local_z, local_y, local_x),
      at::xpu::getCurrentXPUStream(),
      0,
      idata,
      odata,
      nc,
      height1,
      width1,
      height2,
      width2,
      height_scale,
      width_scale,
      index_op);
}

template <typename scalar_t, typename index_op_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void upsample_nearest2d_channels_last_kernel(
    const scalar_t* RESTRICT idata,
    scalar_t* RESTRICT odata,
    const size_t channels,
    const size_t height1,
    const size_t width1,
    const size_t height2,
    const size_t width2,
    float height_scale,
    float width_scale,
    const size_t out_numel,
    index_op_t index_op) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  size_t index = item.get_global_linear_id();
  const size_t stride = item.get_global_range(0);

  for (; index < out_numel; index += stride) {
    const size_t c = index % channels;
    const size_t w2 = (index / channels) % width2;
    const size_t h2 = (index / channels / width2) % height2;
    const size_t n = index / channels / width2 / height2;

    const size_t h1 =
        height1 == height2 ? h2 : index_op(height_scale, h2, height1);
    const size_t w1 = width1 == width2 ? w2 : index_op(width_scale, w2, width1);

    odata[index] =
        idata[idx_cl<size_t>(n, h1, w1, c, height1, width1, channels)];
  }
}

template <typename scalar_t, typename index_op_t>
void upsample_nearest2d_channels_last_frame(
    const scalar_t* idata,
    scalar_t* odata,
    const size_t channels,
    const size_t height1,
    const size_t width1,
    const size_t height2,
    const size_t width2,
    float height_scale,
    float width_scale,
    const size_t out_numel,
    index_op_t index_op) {
  const auto launch = [&]<typename Value>() {
    constexpr size_t pack = sizeof(Value) / sizeof(scalar_t);
    const size_t count = out_numel / pack;
    int64_t work_group_size = at::xpu::getDeviceMaxSubGroupSize() *
        at::xpu::getDeviceEUCountPerXeCore();
    int64_t global_range =
        (count + work_group_size - 1) / work_group_size * work_group_size;
    int64_t max_groups = at::xpu::getDeviceMaxWorkItems() / work_group_size;
    max_groups = std::max<int64_t>(1, max_groups);
    global_range =
        std::min<int64_t>(global_range, max_groups * work_group_size);

    sycl_kernel_submit<
        upsample_nearest2d_channels_last_kernel<Value, index_op_t>>(
        global_range,
        work_group_size,
        at::xpu::getCurrentXPUStream(),
        0,
        reinterpret_cast<const Value*>(idata),
        reinterpret_cast<Value*>(odata),
        channels / pack,
        height1,
        width1,
        height2,
        width2,
        height_scale,
        width_scale,
        count,
        index_op);
  };
  if constexpr (
      !std::is_same_v<index_op_t, NearestExactIndexOp> &&
      (std::is_same_v<scalar_t, c10::Half> ||
       std::is_same_v<scalar_t, c10::BFloat16>)) {
    using Wide = memory::aligned_vector<scalar_t, 8>;
    using Pair = memory::aligned_vector<scalar_t, 2>;
    const auto addresses =
        reinterpret_cast<uintptr_t>(idata) | reinterpret_cast<uintptr_t>(odata);
    if (channels % 8 == 0 && addresses % alignof(Wide) == 0) {
      launch.template operator()<Wide>();
      return;
    }
    if (channels % 2 == 0 && addresses % alignof(Pair) == 0) {
      launch.template operator()<Pair>();
      return;
    }
  }
  launch.template operator()<scalar_t>();
}

void upsample_nearest2d_kernel(
    const Tensor& output,
    const Tensor& input_,
    IntArrayRef output_size,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    bool is_exact) {
  TensorArg input_arg{input_, "input_", 1};
  TensorArg output_arg{output, "output", 2};
  checkAllSameGPU(__func__, {input_arg, output_arg});
  if (input_.numel() == 0) {
    return;
  }

  int output_height = output_size[0];
  int output_width = output_size[1];

  int nbatch = input_.size(0);
  int channels = input_.size(1);
  int input_height = input_.size(2);
  int input_width = input_.size(3);

  const float height_scale =
      compute_scales_value<float>(scales_h, input_height, output_height);
  const float width_scale =
      compute_scales_value<float>(scales_w, input_width, output_width);

  const auto memory_format = input_.suggest_memory_format();

  if (input_.sizes() == output.sizes()) {
    output.copy_(input_);
    return;
  }
  // heuristic: only use channels_last path when it's faster than the
  // contiguous path
  if (memory_format == at::MemoryFormat::ChannelsLast && channels >= 4 &&
      output.is_contiguous(memory_format)) {
    at::Tensor input = input_.contiguous(at::MemoryFormat::ChannelsLast);

    TORCH_CHECK(
        input.numel() < std::numeric_limits<int64_t>::max(),
        "upsample_nearest_nhwc only supports input tensors with less than 2^63 - 1 elements");
    TORCH_CHECK(
        output.numel() < std::numeric_limits<int64_t>::max(),
        "upsample_nearest_nhwc only supports output tensors with less than 2^63 - 1 elements");

    AT_DISPATCH_FLOATING_TYPES_AND3(
        ScalarType::BFloat16,
        ScalarType::Half,
        ScalarType::Byte,
        input.scalar_type(),
        "upsample_nearest2d_channels_last_xpu",
        [&] {
          const scalar_t* idata = input.const_data_ptr<scalar_t>();
          scalar_t* odata = output.mutable_data_ptr<scalar_t>();
          if (is_exact) {
            upsample_nearest2d_channels_last_frame<scalar_t>(
                idata,
                odata,
                channels,
                input_height,
                input_width,
                output_height,
                output_width,
                height_scale,
                width_scale,
                output.numel(),
                NearestExactIndexOp());
          } else {
            upsample_nearest2d_channels_last_frame<scalar_t>(
                idata,
                odata,
                channels,
                input_height,
                input_width,
                output_height,
                output_width,
                height_scale,
                width_scale,
                output.numel(),
                NearestIndexOp());
          }
        });
  } else {
    // This is needed for non-contiguous tensors.
    Tensor output_c = output.is_contiguous()
        ? output
        : at::empty(output.sizes(), output.options());
    Tensor input = input_.contiguous();

    int nc = nbatch * channels;

    AT_DISPATCH_FLOATING_TYPES_AND3(
        ScalarType::BFloat16,
        ScalarType::Half,
        ScalarType::Byte,
        input.scalar_type(),
        "upsample_nearest2d_xpu",
        [&] {
          auto idata = input.const_data_ptr<scalar_t>();
          auto odata = output_c.mutable_data_ptr<scalar_t>();
          if (is_exact) {
            upsample_nearest2d_frame<scalar_t>(
                idata,
                odata,
                nc,
                input_height,
                input_width,
                output_height,
                output_width,
                height_scale,
                width_scale,
                NearestExactIndexOp());
          } else {
            upsample_nearest2d_frame<scalar_t>(
                idata,
                odata,
                nc,
                input_height,
                input_width,
                output_height,
                output_width,
                height_scale,
                width_scale,
                NearestIndexOp());
          }
        });

    if (!output.is_contiguous()) {
      output.copy_(output_c);
    }
  }
}
} // namespace xpu
} // namespace at::native
