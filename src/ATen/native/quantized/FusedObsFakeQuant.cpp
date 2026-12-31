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
#include <ATen/core/Tensor.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#else
#include <ATen/ops/_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.h>
#include <ATen/ops/fake_quantize_per_channel_affine_cachemask.h>
#include <ATen/ops/ones_like.h>
#endif

#include <ATen/native/quantized/sycl/FusedObsFakeQuantKernels.h>
#include <ATen/native/xpu/sycl/NumericLimits.h>

namespace at {
namespace native {

std::tuple<at::Tensor, at::Tensor> fused_moving_avg_obs_fake_quant_xpu(
    const at::Tensor& x,
    const at::Tensor& observer_on,
    const at::Tensor& fake_quant_on,
    at::Tensor& running_min,
    at::Tensor& running_max,
    at::Tensor& scale,
    at::Tensor& zero_point,
    const double averaging_const,
    const int64_t quant_min,
    const int64_t quant_max,
    const int64_t ch_axis,
    bool per_row_fq,
    bool symmetric_quant) {
  const auto x_dim = x.dim();
  TORCH_CHECK(
      ch_axis >= -x_dim && ch_axis < x_dim,
      "Error in fused_moving_avg_obs_fq_helper: ch_axis ",
      ch_axis,
      " is out of range for tensor with ",
      x_dim,
      " dimensions");
  const auto wrapped_ch_axis = ch_axis < 0 ? ch_axis + x_dim : ch_axis;

  // Calculate the size of the dimension we need to quantize over,
  // For per-channel quant we default to axis 0, since it is only for
  // weight quantization currently.
  int64_t size = 1;

  if (per_row_fq) {
    at::Tensor y = x;
    if (x.dim() != 2) {
      auto res = DimVector(x.sizes());
      std::iota(res.begin(), res.end(), 0);
      res[wrapped_ch_axis] = 0;
      res[0] = wrapped_ch_axis;

      y = x.permute(res);
      y = y.flatten(1);
    }
    size = x.size(wrapped_ch_axis);
    if (running_min.numel() == 0) {
      running_min.resize_(size).fill_(at::numeric_limits<float>::upper_bound());
      running_max.resize_(size).fill_(at::numeric_limits<float>::lower_bound());
      scale.resize_(size);
      zero_point.resize_(size);
    }
    native::xpu::_calculate_moving_average(
        y,
        observer_on.to(at::kLong),
        running_min,
        running_max,
        averaging_const,
        size,
        per_row_fq);
  } else {
    // The per-tensor observer is a full min/max reduction, so element order
    // does not matter. aminmax(x) copies non-contiguous inputs (e.g.
    // channels_last) to contiguous; view a dense input as 1-D instead.
    const auto x_flat = x.is_non_overlapping_and_dense()
        ? x.as_strided({x.numel()}, {1})
        : x.contiguous();
    native::xpu::_calculate_moving_average(
        x_flat,
        observer_on.to(at::kLong),
        running_min,
        running_max,
        averaging_const,
        size,
        per_row_fq);
  }

  at::Tensor scale_for_qparams =
      scale.scalar_type() == at::kFloat ? scale : scale.to(at::kFloat);
  at::Tensor zero_point_for_qparams = zero_point.scalar_type() == at::kInt
      ? zero_point
      : zero_point.to(at::kInt);

  float* scale_ptr = scale_for_qparams.data_ptr<float>();
  int32_t* zp_ptr = zero_point_for_qparams.data_ptr<int32_t>();

  native::xpu::_calc_moving_avg_qparams_helper(
      fake_quant_on.to(at::kLong),
      running_min,
      running_max,
      scale_ptr,
      zp_ptr,
      quant_min,
      quant_max,
      symmetric_quant,
      size,
      per_row_fq);

  if (!scale_for_qparams.is_same(scale)) {
    scale.copy_(scale_for_qparams);
  }
  if (!zero_point_for_qparams.is_same(zero_point)) {
    zero_point.copy_(zero_point_for_qparams);
  }

  const bool needs_double_fallback = x.scalar_type() == at::kDouble;
  const at::Tensor x_for_fake_quant =
      needs_double_fallback ? x.to(at::kFloat) : x;

  std::tuple<at::Tensor, at::Tensor> out;

  if (per_row_fq) {
    if (fake_quant_on.item().toInt()) {
      out = at::fake_quantize_per_channel_affine_cachemask(
          x_for_fake_quant,
          scale_for_qparams,
          zero_point_for_qparams,
          0,
          quant_min,
          quant_max);
    } else {
      auto mask = at::ones_like(x, at::kBool, MemoryFormat::Preserve);
      out = std::make_tuple(x.clone(), mask);
    }
  } else {
    out = at::_fake_quantize_per_tensor_affine_cachemask_tensor_qparams(
        x_for_fake_quant,
        scale_for_qparams,
        zero_point_for_qparams,
        fake_quant_on.to(at::kLong),
        quant_min,
        quant_max);
  }

  if (needs_double_fallback) {
    return std::make_tuple(
        std::get<0>(out).to(x.scalar_type()), std::move(std::get<1>(out)));
  }
  return out;
}

} // namespace native
} // namespace at
