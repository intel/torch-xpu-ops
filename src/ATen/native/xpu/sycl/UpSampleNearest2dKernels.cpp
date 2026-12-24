/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#include <ATen/AccumulateType.h>
#include <ATen/core/Tensor.h>
#include <ATen/native/xpu/sycl/IntegerDivider.h>
#include <ATen/native/xpu/sycl/KernelUtils.h>
#include <ATen/native/xpu/sycl/LaunchUtils.h>
#include <ATen/native/xpu/sycl/MemoryAccessUtils.h>
#include <ATen/native/xpu/sycl/UpSampleNearest2dKernels.h>
#include <ATen/xpu/XPUContext.h>
#include <comm/Runtime.h>
#include <comm/SYCLContext.h>
#include <comm/SYCLHelpers.h>

namespace at::native {
namespace xpu {

// Four channel pairs per forward store can span at most two pixels.
inline bool can_use_upsample_nearest2d_channels_last_packed(
    const Tensor& input,
    const Tensor& output) {
  const auto channels = input.size(1);
  return channels >= 8 && channels % 2 == 0 && input.numel() < INT_MAX &&
      output.numel() < INT_MAX;
}

// Explicit scales must agree with the integer replication implied by the sizes.
inline int upsample_nearest2d_packed_scale(
    const Tensor& input,
    const Tensor& output,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    bool is_exact) {
  constexpr int max_half_pixel_extent = 1
      << (std::numeric_limits<float>::digits - 1);
  if (is_exact &&
      std::max(output.size(2), output.size(3)) > max_half_pixel_extent) {
    return 0;
  }
  if (output.size(2) % input.size(2) || output.size(3) % input.size(3)) {
    return 0;
  }
  const int height_scale = output.size(2) / input.size(2);
  const int width_scale = output.size(3) / input.size(3);
  if (height_scale != width_scale ||
      (height_scale != 2 && height_scale != 4 && height_scale != 8) ||
      (scales_h && *scales_h != height_scale) ||
      (scales_w && *scales_w != width_scale)) {
    return 0;
  }
  return height_scale;
}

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
  auto& queue = at::xpu::getCurrentSYCLQueue();
  int64_t work_group_size = at::xpu::getDeviceMaxSubGroupSize() *
      at::xpu::getDeviceEUCountPerXeCore();
  int64_t global_range =
      (n + work_group_size - 1) / work_group_size * work_group_size;
  sycl_kernel_submit<
      upsample_nearest2d_backward_kernel<scalar_t, accscalar_t, index_bw_op_t>>(
      global_range,
      work_group_size,
      queue,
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

template <typename scalar_t, int scale>
struct UpsampleNearest2dBackwardChannelsLastPackedKernelFunctor {
  void operator()(sycl::nd_item<1> item) const {
    for (int index = item.get_global_linear_id(); index < gi_numel_;
         index += item.get_global_range(0)) {
      const uint32_t pixel = channels_divider_.div(index);
      const uint32_t channel = index - pixel * channels_divider_.divisor;
      const uint32_t batch_height = width_divider_.div(pixel);
      const uint32_t width2 = pixel - batch_height * width_divider_.divisor;
      const uint32_t input_index =
          (batch_height * scale * width_divider_.divisor + width2) * scale *
              channels_divider_.divisor +
          channel;
      memory::aligned_vector<float, 2> grad{{0.f, 0.f}};
#pragma unroll
      for (int height_offset = 0; height_offset < scale; ++height_offset) {
#pragma unroll
        for (int width_offset = 0; width_offset < scale; ++width_offset) {
          const auto values =
              go_[input_index +
                  (height_offset * width_divider_.divisor * scale +
                   width_offset) *
                      channels_divider_.divisor];
#pragma unroll
          for (int lane = 0; lane < 2; ++lane)
            grad[lane] += static_cast<float>(values[lane]);
        }
      }
      const memory::aligned_vector<scalar_t, 2> values{
          {static_cast<scalar_t>(grad[0]), static_cast<scalar_t>(grad[1])}};
      gi_[index] = values;
    }
  }

  UpsampleNearest2dBackwardChannelsLastPackedKernelFunctor(
      const memory::aligned_vector<scalar_t, 2>* go,
      memory::aligned_vector<scalar_t, 2>* gi,
      int channels,
      int width2,
      int gi_numel)
      : go_(go),
        gi_(gi),
        gi_numel_(gi_numel),
        channels_divider_(channels),
        width_divider_(width2) {}

 private:
  const memory::aligned_vector<scalar_t, 2>* go_;
  memory::aligned_vector<scalar_t, 2>* gi_;
  int gi_numel_;
  at::detail::IntDivider<uint32_t> channels_divider_;
  at::detail::IntDivider<uint32_t> width_divider_;
};

template <typename scalar_t>
void upsample_nearest2d_backward_channels_last_packed_frame(
    const scalar_t* go,
    scalar_t* gi,
    int channels,
    int width2,
    int gi_numel,
    int scale) {
  auto& queue = at::xpu::getCurrentSYCLQueue();
  constexpr int work_group_size = 256;
  const int groups = xpuKernelLoopGroupRange(gi_numel, work_group_size);
  const auto* packed_go =
      reinterpret_cast<const memory::aligned_vector<scalar_t, 2>*>(go);
  auto* packed_gi = reinterpret_cast<memory::aligned_vector<scalar_t, 2>*>(gi);
  auto launch = [&](auto caller) {
    sycl_kernel_submit(
        groups * work_group_size, work_group_size, queue, caller);
  };
  if (scale == 2) {
    launch(
        UpsampleNearest2dBackwardChannelsLastPackedKernelFunctor<scalar_t, 2>(
            packed_go, packed_gi, channels, width2, gi_numel));
  } else if (scale == 4) {
    launch(
        UpsampleNearest2dBackwardChannelsLastPackedKernelFunctor<scalar_t, 4>(
            packed_go, packed_gi, channels, width2, gi_numel));
  } else {
    launch(
        UpsampleNearest2dBackwardChannelsLastPackedKernelFunctor<scalar_t, 8>(
            packed_go, packed_gi, channels, width2, gi_numel));
  }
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
  auto& queue = at::xpu::getCurrentSYCLQueue();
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
      queue,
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
          if constexpr (
              std::is_same_v<scalar_t, c10::Half> ||
              std::is_same_v<scalar_t, c10::BFloat16>) {
            if (can_use_upsample_nearest2d_channels_last_packed(
                    grad_output, grad_input) &&
                reinterpret_cast<uintptr_t>(go) %
                        alignof(memory::aligned_vector<scalar_t, 2>) ==
                    0 &&
                reinterpret_cast<uintptr_t>(gi) %
                        alignof(memory::aligned_vector<scalar_t, 2>) ==
                    0) {
              const int scale = upsample_nearest2d_packed_scale(
                  grad_input, grad_output, scales_h, scales_w, is_exact);
              if (scale != 0) {
                upsample_nearest2d_backward_channels_last_packed_frame<
                    scalar_t>(
                    go,
                    gi,
                    channels / 2,
                    input_width,
                    static_cast<int>(grad_input.numel() / 2),
                    scale);
                return;
              }
            }
          }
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
    grad_input.zero_();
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
  auto& queue = at::xpu::getCurrentSYCLQueue();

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
      queue,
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

template <typename scalar_t, int scale, bool wide_load>
struct UpsampleNearest2dChannelsLastPackedKernelFunctor {
  void operator()(sycl::nd_item<1> item) const {
    const int stride = item.get_global_range(0) * kPackedPairs;
    for (int pair_index = item.get_global_linear_id() * kPackedPairs;
         pair_index < output_pairs_;
         pair_index += stride) {
      using Vector = memory::aligned_vector<scalar_t, kPackedValues>;
      const uint32_t pixel = channels_divider_.div(pair_index);
      const uint32_t channel = pair_index - pixel * channels_divider_.divisor;
      const uint32_t batch_height = width_divider_.div(pixel);
      const uint32_t width2 = pixel - batch_height * width_divider_.divisor;
      const uint32_t batch = height_divider_.div(batch_height);
      const uint32_t height2 = batch_height - batch * height_divider_.divisor;
      const uint32_t input_index =
          ((batch * height1_ + height2 / scale) * width1_ + width2 / scale) *
              channels_divider_.divisor +
          channel;
      auto* destination = reinterpret_cast<Vector*>(odata_ + pair_index * 2);
      if constexpr (wide_load) {
        *destination =
            *reinterpret_cast<const Vector*>(idata_ + input_index * 2);
        continue;
      }
      Vector values;
      // An eight-element store can cross one channel boundary. If that output
      // pixel repeats the same input column (or row), rewind by one input
      // pixel (or row); otherwise consecutive input elements are already
      // correct.
      const int delta = width2 == width2_ - 1
          ? ((height2 % scale == scale - 1)
                 ? 0
                 : -width1_ * static_cast<int>(channels_divider_.divisor))
          : ((width2 % scale == scale - 1)
                 ? 0
                 : -static_cast<int>(channels_divider_.divisor));
#pragma unroll
      for (int lane = 0; lane < kPackedPairs; ++lane) {
        const int source_index =
            (static_cast<int>(input_index) + lane +
             (channel + lane >= channels_divider_.divisor ? delta : 0)) *
            2;
        const auto pair =
            *reinterpret_cast<const memory::aligned_vector<scalar_t, 2>*>(
                idata_ + source_index);
        values[lane * 2] = pair[0];
        values[lane * 2 + 1] = pair[1];
      }
      *destination = values;
    }
  }

  UpsampleNearest2dChannelsLastPackedKernelFunctor(
      const scalar_t* idata,
      scalar_t* odata,
      int channels,
      int height1,
      int width1,
      int height2,
      int width2,
      int out_numel)
      : idata_(idata),
        odata_(odata),
        height1_(height1),
        width1_(width1),
        width2_(width2),
        output_pairs_(out_numel / 2),
        channels_divider_(channels / 2),
        width_divider_(width2),
        height_divider_(height2) {}

 private:
  static constexpr int kPackedValues = 8;
  static constexpr int kPackedPairs = kPackedValues / 2;
  const scalar_t* idata_;
  scalar_t* odata_;
  int height1_;
  int width1_;
  int width2_;
  int output_pairs_;
  at::detail::IntDivider<uint32_t> channels_divider_;
  at::detail::IntDivider<uint32_t> width_divider_;
  at::detail::IntDivider<uint32_t> height_divider_;
};

template <typename scalar_t>
void upsample_nearest2d_channels_last_packed_frame(
    const scalar_t* idata,
    scalar_t* odata,
    int channels,
    int height1,
    int width1,
    int height2,
    int width2,
    int out_numel,
    int scale) {
  auto& queue = at::xpu::getCurrentSYCLQueue();
  constexpr int work_group_size = 256;
  constexpr int packed_values_per_item = 8;
  const int items = (out_numel - 1) / packed_values_per_item + 1;
  const int groups = xpuKernelLoopGroupRange(items, work_group_size);
  using Vector = memory::aligned_vector<scalar_t, packed_values_per_item>;
  const bool wide_load = channels % packed_values_per_item == 0 &&
      reinterpret_cast<uintptr_t>(idata) % alignof(Vector) == 0;
  auto launch = [&](auto factor, auto wide) {
    using Kernel = UpsampleNearest2dChannelsLastPackedKernelFunctor<
        scalar_t,
        decltype(factor)::value,
        decltype(wide)::value>;
    Kernel caller(
        idata, odata, channels, height1, width1, height2, width2, out_numel);
    sycl_kernel_submit(
        groups * work_group_size, work_group_size, queue, caller);
  };
  auto dispatch = [&](auto factor) {
    if (wide_load) {
      launch(factor, std::true_type{});
    } else {
      launch(factor, std::false_type{});
    }
  };
  if (scale == 2) {
    dispatch(std::integral_constant<int, 2>{});
  } else if (scale == 4) {
    dispatch(std::integral_constant<int, 4>{});
  } else {
    dispatch(std::integral_constant<int, 8>{});
  }
}

template <typename scalar_t, typename index_op_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void upsample_nearest2d_channels_last_kernel(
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
  auto& queue = at::xpu::getCurrentSYCLQueue();

  int64_t work_group_size = at::xpu::getDeviceMaxSubGroupSize() *
      at::xpu::getDeviceEUCountPerXeCore();
  int64_t global_range =
      (out_numel + work_group_size - 1) / work_group_size * work_group_size;
  int64_t max_groups = at::xpu::getDeviceMaxWorkItems() / work_group_size;
  max_groups = std::max<int64_t>(1, max_groups);
  global_range = std::min<int64_t>(global_range, max_groups * work_group_size);

  sycl_kernel_submit<
      upsample_nearest2d_channels_last_kernel<scalar_t, index_op_t>>(
      global_range,
      work_group_size,
      queue,
      0,
      idata,
      odata,
      channels,
      height1,
      width1,
      height2,
      width2,
      height_scale,
      width_scale,
      out_numel,
      index_op);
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
          if constexpr (
              std::is_same_v<scalar_t, c10::Half> ||
              std::is_same_v<scalar_t, c10::BFloat16>) {
            if (can_use_upsample_nearest2d_channels_last_packed(
                    input, output) &&
                reinterpret_cast<uintptr_t>(idata) %
                        alignof(memory::aligned_vector<scalar_t, 2>) ==
                    0 &&
                reinterpret_cast<uintptr_t>(odata) %
                        alignof(memory::aligned_vector<scalar_t, 8>) ==
                    0) {
              const int scale = upsample_nearest2d_packed_scale(
                  input, output, scales_h, scales_w, is_exact);
              if (scale != 0) {
                upsample_nearest2d_channels_last_packed_frame(
                    idata,
                    odata,
                    channels,
                    input_height,
                    input_width,
                    output_height,
                    output_width,
                    static_cast<int>(output.numel()),
                    scale);
                return;
              }
            }
          }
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
