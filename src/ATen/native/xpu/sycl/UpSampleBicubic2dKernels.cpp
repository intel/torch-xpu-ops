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

#include <ATen/xpu/XPUContext.h>
#include <comm/Macros.h>
// clang-format off
DISABLE_RETURN_TYPE_WARNING_BEGIN
// clang-format on

#include <ATen/AccumulateType.h>
#include <ATen/Dispatch.h>
#include <ATen/TensorUtils.h>
#include <ATen/ceil_div.h>
#include <ATen/native/CanUse32BitIndexMath.h>
#include <ATen/native/xpu/UpSample.h>
#include <comm/SYCLContext.h>
#include <comm/SYCLHelpers.h>

#include <ATen/native/xpu/sycl/UpSampleBicubic2dKernels.h>

namespace at::native::xpu {

template <typename scalar_t, typename accscalar_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (sycl::ext::oneapi::experimental::nd_range_kernel<1>))
void upsample_bicubic2d_kernel(
    PackedTensorAccessor64<scalar_t, 4> out_data,
    const PackedTensorAccessor64<const scalar_t, 4> in_data,
    int64_t onum,
    bool align_corners,
    accscalar_t height_scale,
    accscalar_t width_scale) {
  sycl::nd_item<1> item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
  int global_id = item.get_global_linear_id();
  const int nbatch = in_data.size(0);
  const int channels = in_data.size(1);
  const int input_height = in_data.size(2);
  const int input_width = in_data.size(3);
  const int output_height = out_data.size(2);
  const int output_width = out_data.size(3);
  if (global_id < output_height * output_width) {
    const int output_x = global_id % output_width;
    const int output_y = global_id / output_width;
    if (input_height == output_height && input_width == output_width) {
      for (int n = 0; n < nbatch; n++) {
        for (int c = 0; c < channels; c++) {
          auto val = in_data[n][c][output_y][output_x];
          out_data[n][c][output_y][output_x] = val;
        }
      }
      return;
    }

    // Interpolation kernel
    accscalar_t real_x = area_pixel_compute_source_index(
        width_scale, output_x, align_corners, /*cubic=*/true);
    int in_x = floorf(real_x);
    accscalar_t t_x = real_x - in_x;

    accscalar_t real_y = area_pixel_compute_source_index(
        height_scale, output_y, align_corners, /*cubic=*/true);
    int in_y = floorf(real_y);
    accscalar_t t_y = real_y - in_y;
    for (int n = 0; n < nbatch; n++) {
      for (int c = 0; c < channels; c++) {
        accscalar_t coefficients[4];
        for (int k = 0; k < 4; k++) {
          coefficients[k] = cubic_interp1d<scalar_t, accscalar_t>(
              upsample_get_value_bounded<scalar_t>(
                  in_data,
                  n,
                  c,
                  input_width,
                  input_height,
                  in_x - 1,
                  in_y - 1 + k),
              upsample_get_value_bounded<scalar_t>(
                  in_data,
                  n,
                  c,
                  input_width,
                  input_height,
                  in_x + 0,
                  in_y - 1 + k),
              upsample_get_value_bounded<scalar_t>(
                  in_data,
                  n,
                  c,
                  input_width,
                  input_height,
                  in_x + 1,
                  in_y - 1 + k),
              upsample_get_value_bounded<scalar_t>(
                  in_data,
                  n,
                  c,
                  input_width,
                  input_height,
                  in_x + 2,
                  in_y - 1 + k),
              t_x);
        }

        out_data[n][c][output_y][output_x] =
            static_cast<scalar_t>(cubic_interp1d<accscalar_t, accscalar_t>(
                coefficients[0],
                coefficients[1],
                coefficients[2],
                coefficients[3],
                t_y));
      }
    }
  }
}

template <typename scalar_t, typename accscalar_t>
static void launch_upsample_bicubic2d_out_kernel(
    PackedTensorAccessor64<scalar_t, 4> odata,
    const PackedTensorAccessor64<const scalar_t, 4> idata,
    int64_t onum,
    bool align_corners,
    const accscalar_t height_scale,
    const accscalar_t width_scale) {
  int64_t wg_size = at::xpu::getKernelMaxWorkGroupSize<
      upsample_bicubic2d_kernel<scalar_t, accscalar_t>>();
  int64_t num_wg = at::ceil_div(onum, wg_size);

  sycl_kernel_submit<upsample_bicubic2d_kernel<scalar_t, accscalar_t>>(
      num_wg * wg_size,
      wg_size,
      getCurrentXPUStream(),
      0,
      odata,
      idata,
      onum,
      align_corners,
      height_scale,
      width_scale);
}

constexpr int kBicubicInterpolationTaps = 4;
// Seven consecutive output centers share ten source rows instead of 28.
constexpr int kBicubicRowsPerWorkItem = 7;
constexpr int kBicubicReusedInputRows =
    kBicubicRowsPerWorkItem + kBicubicInterpolationTaps - 1;

static inline int bicubic_source_center(float coordinate) {
  return static_cast<int>(sycl::floor(coordinate));
}

template <typename accscalar_t>
static inline accscalar_t bicubic_weighted_sum(
    const accscalar_t* values,
    const accscalar_t* weights) {
  return values[0] * weights[0] + values[1] * weights[1] +
      values[2] * weights[2] + values[3] * weights[3];
}

template <typename scalar_t, typename accscalar_t, typename index_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (sycl::ext::oneapi::experimental::nd_range_kernel<1>))
void upsample_bicubic2d_row_reuse_kernel(
    GenericPackedTensorAccessor<scalar_t, 4, DefaultPtrTraits, index_t> output,
    GenericPackedTensorAccessor<const scalar_t, 4, DefaultPtrTraits, index_t>
        input,
    bool channels_last,
    bool align_corners,
    accscalar_t height_scale,
    accscalar_t width_scale) {
  const int64_t work_item = sycl::ext::oneapi::this_work_item::get_nd_item<1>()
                                .get_global_linear_id();
  const index_t row_width = output.size(3) * output.size(1);
  const index_t tile_count =
      at::ceil_div(int64_t(output.size(2)), int64_t(kBicubicRowsPerWorkItem));
  if (work_item >= int64_t(tile_count) * row_width) {
    return;
  }
  const index_t offset = work_item;
  // Map adjacent work-items along the faster output dimension. Neither tensor
  // needs to be dense.
  const index_t output_y =
      (channels_last ? offset / row_width
                     : (offset / output.size(3)) % tile_count) *
      kBicubicRowsPerWorkItem;
  const index_t output_x = channels_last ? (offset % row_width) / output.size(1)
                                         : offset % output.size(3);
  const index_t channel = channels_last
      ? offset % output.size(1)
      : offset / (tile_count * output.size(3));
  const int valid_rows =
      sycl::min(index_t(kBicubicRowsPerWorkItem), output.size(2) - output_y);
  const accscalar_t real_x = area_pixel_compute_source_index(
      width_scale, output_x, align_corners, true);
  const int input_x = bicubic_source_center(real_x);
  accscalar_t width_weights[kBicubicInterpolationTaps];
  get_cubic_upsampling_coefficients(width_weights, real_x - input_x);
  index_t column_offsets[kBicubicInterpolationTaps];
#pragma unroll
  for (int column = 0; column < kBicubicInterpolationTaps; ++column) {
    column_offsets[column] =
        sycl::clamp(
            input_x - 1 + column, 0, static_cast<int>(input.size(3)) - 1) *
        input.stride(3);
  }
  const auto interpolate_row = [&](const scalar_t* source, int input_y) {
    const auto bounded =
        sycl::clamp(input_y, 0, static_cast<int>(input.size(2)) - 1);
    const scalar_t* source_row = source + bounded * input.stride(2);
    accscalar_t values[kBicubicInterpolationTaps];
#pragma unroll
    for (int tap = 0; tap < kBicubicInterpolationTaps; ++tap) {
      values[tap] = static_cast<accscalar_t>(source_row[column_offsets[tap]]);
    }
    return bicubic_weighted_sum(values, width_weights);
  };
  const int first_center =
      bicubic_source_center(area_pixel_compute_source_index(
          height_scale, output_y, align_corners, true));
  bool consecutive = true;
#pragma unroll
  for (int row = 1; row < kBicubicRowsPerWorkItem; ++row) {
    if (row < valid_rows) {
      const int center = bicubic_source_center(area_pixel_compute_source_index(
          height_scale, output_y + row, align_corners, true));
      consecutive = consecutive && center == first_center + row;
    }
  }
  if (!consecutive) {
#pragma unroll 1
    for (int row = 0; row < kBicubicRowsPerWorkItem; ++row) {
      if (row < valid_rows) {
        const accscalar_t real_y = area_pixel_compute_source_index(
            height_scale, output_y + row, align_corners, true);
        const int center = bicubic_source_center(real_y);
        accscalar_t weights[kBicubicInterpolationTaps];
        get_cubic_upsampling_coefficients(weights, real_y - center);
        for (index_t batch = 0; batch < input.size(0); ++batch) {
          const scalar_t* source = input.data() + batch * input.stride(0) +
              channel * input.stride(1);
          accscalar_t horizontal[kBicubicInterpolationTaps];
#pragma unroll
          for (int tap = 0; tap < kBicubicInterpolationTaps; ++tap) {
            horizontal[tap] = interpolate_row(source, center - 1 + tap);
          }
          output[batch][channel][output_y + row][output_x] =
              static_cast<scalar_t>(bicubic_weighted_sum(horizontal, weights));
        }
      }
    }
    return;
  }
  accscalar_t height_weights[kBicubicRowsPerWorkItem]
                            [kBicubicInterpolationTaps];
#pragma unroll
  for (int row = 0; row < kBicubicRowsPerWorkItem; ++row) {
    const int valid_row = sycl::min(row, valid_rows - 1);
    const accscalar_t real_y = area_pixel_compute_source_index(
        height_scale, output_y + valid_row, align_corners, true);
    get_cubic_upsampling_coefficients(
        height_weights[row], real_y - (first_center + valid_row));
  }
  for (index_t batch = 0; batch < input.size(0); ++batch) {
    const scalar_t* source =
        input.data() + batch * input.stride(0) + channel * input.stride(1);
    scalar_t* destination = output.data() + batch * output.stride(0) +
        output_y * output.stride(2) + output_x * output.stride(3) +
        channel * output.stride(1);
    accscalar_t horizontal[kBicubicReusedInputRows];
#pragma unroll
    for (int row = 0; row < kBicubicReusedInputRows; ++row) {
      horizontal[row] = interpolate_row(source, first_center - 1 + row);
    }
#pragma unroll
    for (int row = 0; row < kBicubicRowsPerWorkItem; ++row) {
      if (row < valid_rows) {
        destination[row * output.stride(2)] = static_cast<scalar_t>(
            bicubic_weighted_sum(horizontal + row, height_weights[row]));
      }
    }
  }
}

template <typename scalar_t, typename accscalar_t, typename index_t>
static void launch_upsample_bicubic2d_row_reuse_kernel(
    GenericPackedTensorAccessor<scalar_t, 4, DefaultPtrTraits, index_t> output,
    GenericPackedTensorAccessor<const scalar_t, 4, DefaultPtrTraits, index_t>
        input,
    bool align_corners,
    const accscalar_t height_scale,
    const accscalar_t width_scale) {
  const int64_t work_items =
      at::ceil_div(int64_t(output.size(2)), int64_t(kBicubicRowsPerWorkItem)) *
      output.size(3) * output.size(1);
  const int64_t group_size = at::xpu::getKernelMaxWorkGroupSize<
      upsample_bicubic2d_row_reuse_kernel<scalar_t, accscalar_t, index_t>>();
  const bool channels_last = output.stride(1) < output.stride(3);
  sycl_kernel_submit<
      upsample_bicubic2d_row_reuse_kernel<scalar_t, accscalar_t, index_t>>(
      at::ceil_div(work_items, group_size) * group_size,
      group_size,
      getCurrentXPUStream(),
      0,
      output,
      input,
      channels_last,
      align_corners,
      height_scale,
      width_scale);
}

void upsample_bicubic2d_kernel(
    const Tensor& output,
    const Tensor& input,
    IntArrayRef output_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  TensorArg input_arg{input, "input", 1}, output_arg{output, "output", 2};
  checkAllSameGPU(__func__, {input_arg, output_arg});

  int output_height = output_size[0];
  int output_width = output_size[1];

  int input_height = input.size(2);
  int input_width = input.size(3);

  output.zero_();

  const int num_output_elements = output_height * output_width;

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      input.scalar_type(),
      "upsample_bicubic2d_xpu",
      [&] {
        auto idata = input.packed_accessor64<const scalar_t, 4>();
        auto odata = output.packed_accessor64<scalar_t, 4>();

        // Get scaling factors
        using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
        const accscalar_t rheight = area_pixel_compute_scale<accscalar_t>(
            input_height, output_height, align_corners, scales_h);
        const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
            input_width, output_width, align_corners, scales_w);

        if constexpr (
            std::is_same_v<scalar_t, c10::Half> ||
            std::is_same_v<scalar_t, c10::BFloat16>) {
          // This scale limit is a performance heuristic. The per-tile
          // consecutive-center check determines whether reuse is valid.
          constexpr float reuse_scale_threshold =
              1.f + 1.f / (kBicubicRowsPerWorkItem - 1);
          constexpr int max_half_channels_last_batch = 48;
          const bool large_half_channels_last =
              std::is_same_v<scalar_t, c10::Half> &&
              output.stride(1) < output.stride(3) &&
              input.size(0) > max_half_channels_last_batch;
          if (!large_half_channels_last && output.numel() &&
              output_height >= kBicubicRowsPerWorkItem && rheight >= 1 &&
              rheight < reuse_scale_threshold &&
              (input_height != output_height || input_width != output_width) &&
              canUse32BitIndexMath(input) && canUse32BitIndexMath(output)) {
            launch_upsample_bicubic2d_row_reuse_kernel<
                scalar_t,
                accscalar_t,
                int>(
                output.packed_accessor32<scalar_t, 4>(),
                input.packed_accessor32<const scalar_t, 4>(),
                align_corners,
                rheight,
                rwidth);
            return;
          }
        }
        launch_upsample_bicubic2d_out_kernel<scalar_t, accscalar_t>(
            odata, idata, num_output_elements, align_corners, rheight, rwidth);
      });
}

template <typename scalar_t, typename accscalar_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (sycl::ext::oneapi::experimental::nd_range_kernel<1>))
void upsample_bicubic2d_backward_kernel(
    int num_elements,
    accscalar_t height_scale,
    accscalar_t width_scale,
    bool align_corners,
    PackedTensorAccessor64<scalar_t, 4> in_data,
    const PackedTensorAccessor64<const scalar_t, 4> out_data) {
  sycl::nd_item<1> item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
  int index = item.get_global_linear_id();
  const int batchsize = in_data.size(0);
  const int channels = in_data.size(1);
  const int input_height = in_data.size(2);
  const int input_width = in_data.size(3);
  const int output_height = out_data.size(2);
  const int output_width = out_data.size(3);
  if (index >= num_elements) {
    return;
  }
  const int output_x = index % output_width;
  const int output_y = index / output_width;
  // special case: output_xust copy
  if (input_height == output_height && input_width == output_width) {
    for (int n = 0; n < batchsize; n++) {
      for (int c = 0; c < channels; ++c) {
        const scalar_t val = out_data[n][c][output_y][output_x];
        in_data[n][c][output_y][output_x] = val;
      }
    }
    return;
  }

  accscalar_t real_x = area_pixel_compute_source_index(
      width_scale, output_x, align_corners, /*cubic=*/true);
  int input_x = floorf(real_x);
  accscalar_t t_x = real_x - input_x;

  accscalar_t real_y = area_pixel_compute_source_index(
      height_scale, output_y, align_corners, /*cubic=*/true);
  int input_y = floorf(real_y);
  accscalar_t t_y = real_y - input_y;

  accscalar_t x_coeffs[4];
  accscalar_t y_coeffs[4];

  get_cubic_upsampling_coefficients(x_coeffs, t_x);
  get_cubic_upsampling_coefficients(y_coeffs, t_y);

  for (int n = 0; n < batchsize; n++) {
    for (int c = 0; c < channels; ++c) {
      scalar_t out_value = out_data[n][c][output_y][output_x];
      for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
          upsample_increment_value_bounded<scalar_t, accscalar_t>(
              in_data,
              n,
              c,
              input_height,
              input_width,
              input_y - 1 + i,
              input_x - 1 + j,
              out_value * y_coeffs[i] * x_coeffs[j]);
        }
      }
    }
  }
}

template <typename scalar_t, typename accscalar_t>
static void launch_upsample_bicubic2d_backward_out_kernel(
    int64_t num_elements,
    const accscalar_t height_scale,
    const accscalar_t width_scale,
    const bool align_corners,
    PackedTensorAccessor64<scalar_t, 4> idata,
    const PackedTensorAccessor64<const scalar_t, 4> odata) {
  int64_t wg_size = at::xpu::getKernelMaxWorkGroupSize<
      upsample_bicubic2d_backward_kernel<scalar_t, accscalar_t>>();
  int64_t num_wg = at::ceil_div(num_elements, wg_size);

  sycl_kernel_submit<upsample_bicubic2d_backward_kernel<scalar_t, accscalar_t>>(
      num_wg * wg_size,
      wg_size,
      getCurrentXPUStream(),
      0,
      (int)num_elements,
      height_scale,
      width_scale,
      align_corners,
      idata,
      odata);
}

void upsample_bicubic2d_backward_kernel(
    const Tensor& grad_input,
    const Tensor& grad_output_,
    IntArrayRef output_size,
    IntArrayRef input_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  TensorArg grad_input_arg{grad_input, "grad_input", 1},
      grad_output_arg{grad_output_, "grad_output_", 2};
  checkAllSameGPU(__func__, {grad_output_arg, grad_input_arg});

  int output_height = output_size[0];
  int output_width = output_size[1];

  int input_height = input_size[2];
  int input_width = input_size[3];

  Tensor grad_output = grad_output_.contiguous();

  grad_input.zero_();
  const int num_elements = output_height * output_width;
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      grad_output.scalar_type(),
      "upsample_bicubic2d_backward_out_frame",
      [&] {
        using accscalar_t = at::acc_type_device<scalar_t, kXPU>;

        auto idata = grad_input.packed_accessor64<scalar_t, 4>();
        auto odata = grad_output.packed_accessor64<const scalar_t, 4>();

        const accscalar_t rheight = area_pixel_compute_scale<accscalar_t>(
            input_height, output_height, align_corners, scales_h);
        const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
            input_width, output_width, align_corners, scales_w);

        launch_upsample_bicubic2d_backward_out_kernel<scalar_t, accscalar_t>(
            num_elements, rheight, rwidth, align_corners, idata, odata);
      });
}

} // namespace at::native::xpu

// clang-format off
DISABLE_RETURN_TYPE_WARNING_END
// clang-format on
