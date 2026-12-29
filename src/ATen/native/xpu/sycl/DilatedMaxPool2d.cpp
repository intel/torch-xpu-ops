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

#define TORCH_ASSERT_ONLY_METHOD_OPERATORS

#include <ATen/xpu/XPUContext.h>
#include <comm/Macros.h>
// clang-format off
DISABLE_RETURN_TYPE_WARNING_BEGIN
// clang-format on

#include <ATen/AccumulateType.h>
#include <ATen/Dispatch.h>
#include <ATen/native/Pool.h>
#include <ATen/native/utils/ParamUtils.h>
#include <c10/util/safe_conv.h>

#include <ATen/native/xpu/sycl/Atomics.h>
#include <ATen/native/xpu/sycl/BatchKernel.h>
#include <ATen/native/xpu/sycl/IntegerDivider.h>
#include <ATen/native/xpu/sycl/MemoryAccess.h>
#include <ATen/native/xpu/sycl/MemoryAccessUtils.h>
#include <ATen/native/xpu/sycl/NumericLimits.h>

#include <comm/SYCLContext.h>

#include <ATen/native/xpu/sycl/DilatedMaxPool2d.h>

namespace at::native::xpu {

template <typename index_t>
static inline index_t p_start(
    index_t size,
    int pad,
    int kernel,
    int dilation,
    int stride) {
  const auto kernel_extent = static_cast<index_t>((kernel - 1) * dilation + 1);

  return (size + pad < kernel_extent)
      ? index_t(0)
      : (size + pad - kernel_extent) / stride + 1;
}

template <typename index_t>
static inline index_t p_end(
    index_t size,
    int pad,
    index_t pooled_size,
    int stride) {
  return std::min((size + pad) / stride + 1, pooled_size);
}

static inline bool can_use_int32_nhwc(
    int64_t nbatch,
    int64_t channels,
    int64_t height,
    int64_t width,
    int64_t pooled_height,
    int64_t pooled_width,
    int64_t in_stride_n,
    int64_t in_stride_c,
    int64_t in_stride_h,
    int64_t in_stride_w) {
  constexpr int64_t int_max = std::numeric_limits<int>::max();

  int64_t max_intra_batch = (height ? (height - 1) * in_stride_h : 0) +
      (width ? (width - 1) * in_stride_w : 0) +
      (channels ? (channels - 1) * in_stride_c : 0);

  int64_t max_input_offset =
      (nbatch ? (nbatch - 1) * in_stride_n : 0) + max_intra_batch;

  if (max_input_offset > int_max)
    return false;

  int64_t out_batch_stride = pooled_height * pooled_width * channels;
  if ((nbatch ? (nbatch - 1) * out_batch_stride : 0) > int_max)
    return false;

  if (height * width > int_max)
    return false;

  return true;
}

static inline bool can_use_int32_nchw(
    int64_t nbatch,
    int64_t channels,
    int64_t height,
    int64_t width,
    int64_t pooled_height,
    int64_t pooled_width) {
  int64_t hw = height * width;
  return can_use_int32_nhwc(
      nbatch,
      channels,
      height,
      width,
      pooled_height,
      pooled_width,
      channels * hw, // in_stride_n
      hw, // in_stride_c
      width, // in_stride_h
      1 // in_stride_w
  );
}

template <typename scalar_t, bool is_channels_last, typename index_t = int>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<2>))
void max_pool2d_kernel_impl(
    scalar_t* output,
    int64_t* indices,
    const scalar_t* input,
    index_t numPlane,
    index_t inputSizeH,
    index_t inputSizeW,
    index_t outputSizeH,
    index_t outputSizeW,
    int kH,
    int kW,
    int dH,
    int dW,
    int padH,
    int padW,
    int dilationH,
    int dilationW,
    index_t stride,
    BatchKernelConfig cfg) {
  auto item = syclext::this_work_item::get_nd_item<2>();
  auto desc = cfg.get_item_desc(item);

  do {
    if (desc.glb_problem < cfg.problem_) {
      index_t outputIndex = desc.glb_problem;
      index_t batch = outputIndex / stride;
      index_t plane, outputH, outputW;
      index_t load_offset, store_offset;
      if constexpr (is_channels_last) {
        plane = outputIndex % numPlane;
        outputH = outputIndex / numPlane / outputSizeW % outputSizeH;
        outputW = outputIndex / numPlane % outputSizeW;
        store_offset = batch * outputSizeH * outputSizeW * numPlane + plane +
            outputH * outputSizeW * numPlane + outputW * numPlane;
      } else {
        plane = (outputIndex / outputSizeH / outputSizeW) % numPlane;
        outputH = outputIndex / outputSizeW % outputSizeH;
        outputW = outputIndex % outputSizeW;
        store_offset = batch * numPlane * outputSizeH * outputSizeW +
            plane * outputSizeH * outputSizeW + outputH * outputSizeW + outputW;
      }
      scalar_t maxVal = at::numeric_limits<scalar_t>::lower_bound();
      index_t StartH = outputH * dH - padH;
      index_t StartW = outputW * dW - padW;
      index_t EndH = std::min(StartH + (kH - 1) * dilationH + 1, inputSizeH);
      index_t EndW = std::min(StartW + (kW - 1) * dilationW + 1, inputSizeW);
      while (StartH < 0)
        StartH += dilationH;
      while (StartW < 0)
        StartW += dilationW;
      index_t maxIndex = StartH * inputSizeW + StartW;
#pragma unroll
      for (index_t h = StartH; h < EndH; h += dilationH) {
#pragma unroll
        for (index_t w = StartW; w < EndW; w += dilationW) {
          if constexpr (is_channels_last) {
            load_offset = batch * inputSizeH * inputSizeW * numPlane + plane +
                h * inputSizeW * numPlane + w * numPlane;
          } else {
            load_offset = batch * numPlane * inputSizeH * inputSizeW +
                plane * inputSizeH * inputSizeW + h * inputSizeW + w;
          }
          scalar_t val = input[load_offset];
          if ((static_cast<scalar_t>(val) > maxVal) || at::_isnan(val)) {
            maxIndex = h * inputSizeW + w;
            maxVal = static_cast<scalar_t>(val);
          }
        }
      }
      indices[store_offset] = maxIndex;
      output[store_offset] = static_cast<scalar_t>(maxVal);
    }
  } while (cfg.next(item, desc));
}

template <
    typename scalar_t,
    typename vec_t,
    int vec_size,
    typename index_t = int>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void max_pool2d_channel_last_vec_kernel_impl(
    vec_t* output_vec,
    int64_t* indices,
    const vec_t* input_vec,
    index_t numBatch,
    index_t numPlane,
    index_t inputSizeH,
    index_t inputSizeW,
    index_t outputSizeH,
    index_t outputSizeW,
    int kH,
    int kW,
    int dH,
    int dW,
    int padH,
    int padW,
    int dilationH,
    int dilationW,
    index_t stride) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  for (auto outputIndex = item.get_global_linear_id();
       outputIndex < numBatch * stride / vec_size;
       outputIndex += item.get_local_range(0) * item.get_group_range(0)) {
    index_t batch = outputIndex / (stride / vec_size);
    index_t plane, outputH, outputW;
    int64_t load_offset, store_offset;
    plane = outputIndex % (numPlane / vec_size);
    outputH = outputIndex / (numPlane / vec_size) / outputSizeW % outputSizeH;
    outputW = outputIndex / (numPlane / vec_size) % outputSizeW;
    store_offset = outputIndex;

    vec_t maxVal_vec;
#pragma unroll
    for (int i = 0; i < vec_size; i++) {
      maxVal_vec[i] = at::numeric_limits<scalar_t>::lower_bound();
    }
    index_t StartH = outputH * dH - padH;
    index_t StartW = outputW * dW - padW;
    index_t EndH = std::min(StartH + (kH - 1) * dilationH + 1, inputSizeH);
    index_t EndW = std::min(StartW + (kW - 1) * dilationW + 1, inputSizeW);
    while (StartH < 0)
      StartH += dilationH;
    while (StartW < 0)
      StartW += dilationW;
    int64_t maxIndex[vec_size];
    for (int i = 0; i < vec_size; i++) {
      maxIndex[i] = StartH * inputSizeW + StartW;
    }
    for (index_t h = StartH; h < EndH; h += dilationH) {
      for (index_t w = StartW; w < EndW; w += dilationW) {
        load_offset = batch * inputSizeH * inputSizeW * numPlane / vec_size +
            plane + h * inputSizeW * numPlane / vec_size +
            w * numPlane / vec_size;
        vec_t val_vec = input_vec[load_offset];
#pragma unroll
        for (int i = 0; i < vec_size; i++) {
          if ((static_cast<scalar_t>(val_vec[i]) > maxVal_vec[i]) ||
              at::_isnan(val_vec[i])) {
            maxIndex[i] = h * inputSizeW + w;
            maxVal_vec[i] = static_cast<scalar_t>(val_vec[i]);
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < vec_size; i++) {
      indices[store_offset * vec_size + i] = maxIndex[i];
    }
    output_vec[store_offset] = maxVal_vec;
  }
}

template <typename scalar_t, bool is_channels_last, typename index_t = int>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<2>))
void max_pool2d_backward_kernel_impl(
    scalar_t* gradInput,
    const scalar_t* gradOutput,
    const int64_t* indices,
    index_t numPlane,
    index_t out_cf_c_stride,
    index_t in_cf_c_stride,
    index_t out_n_stride,
    index_t in_n_stride,
    BatchKernelConfig cfg) {
  auto item = syclext::this_work_item::get_nd_item<2>();
  auto desc = cfg.get_item_desc(item);

  do {
    if (desc.glb_problem < cfg.problem_) {
      index_t batch = desc.glb_problem / out_n_stride;
      index_t outputIndex = desc.glb_problem;
      if constexpr (is_channels_last) {
        index_t plane = outputIndex % numPlane;
        int64_t index = indices[outputIndex];
        index_t gI_offset = batch * in_n_stride + plane + index * numPlane;
        atomicAdd(
            (sycl_global_ptr<scalar_t>)&gradInput[gI_offset],
            gradOutput[outputIndex]);
      } else {
        index_t plane = outputIndex / out_cf_c_stride % numPlane;
        int64_t index = indices[outputIndex];
        index_t gI_offset =
            batch * in_n_stride + plane * in_cf_c_stride + index;
        atomicAdd(
            (sycl_global_ptr<scalar_t>)&gradInput[gI_offset],
            gradOutput[outputIndex]);
      }
    }
  } while (cfg.next(item, desc));
}

template <
    typename scalar_t,
    typename accscalar_t,
    bool is_channels_last,
    typename index_t = int>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<2>))
void max_pool2d_backward_deterministic_kernel_impl(
    scalar_t* gradInput,
    const scalar_t* gradOutput,
    const int64_t* indices,
    index_t numPlane,
    index_t gradInputSizeW,
    index_t gradOutputSizeH,
    index_t gradOutputSizeW,
    index_t out_cf_c_stride,
    index_t in_cf_c_stride,
    index_t out_n_stride,
    index_t in_n_stride,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    BatchKernelConfig cfg) {
  auto item = syclext::this_work_item::get_nd_item<2>();
  auto desc = cfg.get_item_desc(item);
  do {
    if (desc.glb_problem < cfg.problem_) {
      index_t inputIndex = desc.glb_problem;
      index_t batch = inputIndex / in_n_stride;
      index_t plane;
      index_t input_hw_index;
      if constexpr (is_channels_last) {
        plane = inputIndex % numPlane;
        input_hw_index = ((inputIndex % in_n_stride) - plane) / numPlane;
      } else {
        plane = inputIndex / in_cf_c_stride % numPlane;
        input_hw_index = ((inputIndex % in_n_stride)) % in_cf_c_stride;
      }
      index_t inputW = input_hw_index % gradInputSizeW;
      index_t inputH = input_hw_index / gradInputSizeW;
      index_t phstart = p_start(inputH, pad_h, kernel_h, dilation_h, stride_h);
      index_t phend = p_end(inputH, pad_h, gradOutputSizeH, stride_h);
      index_t pwstart = p_start(inputW, pad_w, kernel_w, dilation_w, stride_w);
      index_t pwend = p_end(inputW, pad_w, gradOutputSizeW, stride_w);
      accscalar_t grad = accscalar_t(0);
      if constexpr (is_channels_last) {
        index_t offset = batch * out_n_stride + plane;
        for (index_t ph = phstart; ph < phend; ++ph) {
          for (index_t pw = pwstart; pw < pwend; ++pw) {
            if (indices[offset + (ph * gradOutputSizeW + pw) * numPlane] ==
                input_hw_index) {
              grad += static_cast<accscalar_t>(
                  gradOutput[offset + (ph * gradOutputSizeW + pw) * numPlane]);
            }
          }
        }
      } else {
        index_t offset = batch * out_n_stride + plane * out_cf_c_stride;
        for (index_t ph = phstart; ph < phend; ++ph) {
          for (index_t pw = pwstart; pw < pwend; ++pw) {
            if (indices[offset + ph * gradOutputSizeW + pw] == input_hw_index) {
              grad += static_cast<accscalar_t>(
                  gradOutput[offset + ph * gradOutputSizeW + pw]);
            }
          }
        }
      }
      gradInput[inputIndex] = static_cast<scalar_t>(grad);
    }
  } while (cfg.next(item, desc));
}

template <
    typename scalar_t,
    typename accscalar_t,
    typename vec_t,
    int vec_size,
    typename index_t = int>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void max_pool2d_backward_channel_last_vec_kernel_impl(
    vec_t* gradInput,
    const vec_t* gradOutput,
    const int64_t* indices,
    index_t numPlane,
    index_t gradInputSizeW,
    index_t gradOutputSizeH,
    index_t gradOutputSizeW,
    int64_t gradInputSize,
    index_t out_n_stride,
    index_t in_n_stride,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  for (auto inputIndex = item.get_global_linear_id();
       inputIndex < gradInputSize / vec_size;
       inputIndex += item.get_local_range(0) * item.get_group_range(0)) {
    index_t batch = inputIndex / (in_n_stride / vec_size);
    index_t plane;
    index_t input_hw_index;

    plane = inputIndex % (numPlane / vec_size);

    input_hw_index = ((inputIndex % (in_n_stride / vec_size)) - plane) /
        (numPlane / vec_size);

    index_t inputW = input_hw_index % gradInputSizeW;
    index_t inputH = input_hw_index / gradInputSizeW;
    index_t phstart = p_start(inputH, pad_h, kernel_h, dilation_h, stride_h);
    index_t phend = p_end(inputH, pad_h, gradOutputSizeH, stride_h);
    index_t pwstart = p_start(inputW, pad_w, kernel_w, dilation_w, stride_w);
    index_t pwend = p_end(inputW, pad_w, gradOutputSizeW, stride_w);
    accscalar_t grad_acc[vec_size];
#pragma unroll
    for (int i = 0; i < vec_size; i++) {
      grad_acc[i] = accscalar_t(0);
    }

    index_t offset = batch * out_n_stride / vec_size + plane;
    for (index_t ph = phstart; ph < phend; ++ph) {
      for (index_t pw = pwstart; pw < pwend; ++pw) {
        index_t load_offset = offset +
            ph * gradOutputSizeW * numPlane / vec_size +
            pw * numPlane / vec_size;
        vec_t gout_val_vec = gradOutput[load_offset];
#pragma unroll
        for (int i = 0; i < vec_size; i++) {
          if (indices[load_offset * vec_size + i] == input_hw_index) {
            grad_acc[i] += static_cast<accscalar_t>(gout_val_vec[i]);
          }
        }
      }
    }

    vec_t grad_vec;
#pragma unroll
    for (int i = 0; i < vec_size; i++) {
      grad_vec[i] = static_cast<scalar_t>(grad_acc[i]);
    }
    gradInput[inputIndex] = grad_vec;
  }
}

#define LAUNCH_MAXPOOL_CHANNEL_LAST_VEC(                            \
    scalar_t,                                                       \
    vec_size,                                                       \
    index_t,                                                        \
    num_wg,                                                         \
    wg_size,                                                        \
    queue,                                                          \
    output,                                                         \
    indices,                                                        \
    input,                                                          \
    numBatch,                                                       \
    numPlane,                                                       \
    inputSizeH,                                                     \
    inputSizeW,                                                     \
    outputSizeH,                                                    \
    outputSizeW,                                                    \
    kH,                                                             \
    kW,                                                             \
    dH,                                                             \
    dW,                                                             \
    padH,                                                           \
    padW,                                                           \
    dilationH,                                                      \
    dilationW,                                                      \
    stride)                                                         \
  {                                                                 \
    using vec_t = memory::aligned_vector<scalar_t, vec_size>;       \
    vec_t* output_vec = reinterpret_cast<vec_t*>(output);           \
    const vec_t* input_vec = reinterpret_cast<const vec_t*>(input); \
    sycl_kernel_submit<max_pool2d_channel_last_vec_kernel_impl<     \
        scalar_t,                                                   \
        vec_t,                                                      \
        vec_size,                                                   \
        index_t>>(                                                  \
        num_wg * wg_size,                                           \
        wg_size,                                                    \
        queue,                                                      \
        0,                                                          \
        output_vec,                                                 \
        indices,                                                    \
        input_vec,                                                  \
        numBatch,                                                   \
        numPlane,                                                   \
        inputSizeH,                                                 \
        inputSizeW,                                                 \
        outputSizeH,                                                \
        outputSizeW,                                                \
        kH,                                                         \
        kW,                                                         \
        dH,                                                         \
        dW,                                                         \
        padH,                                                       \
        padW,                                                       \
        dilationH,                                                  \
        dilationW,                                                  \
        stride);                                                    \
  }

template <typename scalar_t, bool is_channels_last, typename index_t = int>
void launch_max_pool2d_kernel(
    scalar_t* output,
    int64_t* indices,
    const scalar_t* input,
    index_t numBatch,
    index_t numPlane,
    index_t inputSizeH,
    index_t inputSizeW,
    index_t outputSizeH,
    index_t outputSizeW,
    int kH,
    int kW,
    int dH,
    int dW,
    int padH,
    int padW,
    int dilationH,
    int dilationW) {
  int64_t outputSize = static_cast<int64_t>(numBatch) *
      static_cast<int64_t>(numPlane) * static_cast<int64_t>(outputSizeH) *
      static_cast<int64_t>(outputSizeW);
  int64_t stride = static_cast<int64_t>(numPlane) *
      static_cast<int64_t>(outputSizeH) * static_cast<int64_t>(outputSizeW);
  int vec_size = 1;
  int thread_slots = at::xpu::getDeviceHWThreads();
  int64_t num_sub_wg;
  int64_t wg_size = at::xpu::getDeviceMaxWorkGroupSize();
  int64_t num_wg;
  if constexpr (is_channels_last) {
    for (vec_size =
             std::min(8, memory::can_vectorize_up_to<scalar_t>((char*)input));
         vec_size > 1;
         vec_size /= 2) {
      if (numPlane % vec_size != 0) {
        continue;
      }
      num_sub_wg = outputSize / vec_size / at::xpu::getDeviceMaxSubGroupSize();
      if (2 * num_sub_wg > thread_slots) {
        int total_thread = outputSize / vec_size;
        num_wg = (total_thread + wg_size - 1) / wg_size;
        break;
      }
    }
    switch (vec_size) {
      case 8:
        LAUNCH_MAXPOOL_CHANNEL_LAST_VEC(
            scalar_t,
            8,
            index_t,
            num_wg,
            wg_size,
            at::xpu::getCurrentXPUStream(),
            output,
            indices,
            input,
            numBatch,
            numPlane,
            inputSizeH,
            inputSizeW,
            outputSizeH,
            outputSizeW,
            kH,
            kW,
            dH,
            dW,
            padH,
            padW,
            dilationH,
            dilationW,
            stride);
        return;
      case 4:
        LAUNCH_MAXPOOL_CHANNEL_LAST_VEC(
            scalar_t,
            4,
            index_t,
            num_wg,
            wg_size,
            at::xpu::getCurrentXPUStream(),
            output,
            indices,
            input,
            numBatch,
            numPlane,
            inputSizeH,
            inputSizeW,
            outputSizeH,
            outputSizeW,
            kH,
            kW,
            dH,
            dW,
            padH,
            padW,
            dilationH,
            dilationW,
            stride);
        return;
      case 2:
        LAUNCH_MAXPOOL_CHANNEL_LAST_VEC(
            scalar_t,
            2,
            index_t,
            num_wg,
            wg_size,
            at::xpu::getCurrentXPUStream(),
            output,
            indices,
            input,
            numBatch,
            numPlane,
            inputSizeH,
            inputSizeW,
            outputSizeH,
            outputSizeW,
            kH,
            kW,
            dH,
            dW,
            padH,
            padW,
            dilationH,
            dilationW,
            stride);
        return;
      default:
        break;
    };
  }

  constexpr auto kptr =
      max_pool2d_kernel_impl<scalar_t, is_channels_last, index_t>;

  BatchKernelConfig cfg = BatchKernelConfig::make_config<kptr>(
      1, outputSize, 1, 1, true, {BatchKernelConfig::Policy::pAdaptive});
  sycl_kernel_submit<kptr>(
      cfg.global_size(),
      cfg.group_size(),
      at::xpu::getCurrentXPUStream(),
      0,
      output,
      indices,
      input,
      numPlane,
      inputSizeH,
      inputSizeW,
      outputSizeH,
      outputSizeW,
      kH,
      kW,
      dH,
      dW,
      padH,
      padW,
      dilationH,
      dilationW,
      stride,
      cfg);
}

#define LAUNCH_MAXPOOL_BACKWARD_CHANNEL_LAST_VEC(                              \
    scalar_t,                                                                  \
    vec_size,                                                                  \
    index_t,                                                                   \
    num_wg,                                                                    \
    wg_size,                                                                   \
    queue,                                                                     \
    gradInput,                                                                 \
    gradOutput,                                                                \
    indices,                                                                   \
    numPlane,                                                                  \
    gradInputSizeW,                                                            \
    gradOutputSizeH,                                                           \
    gradOutputSizeW,                                                           \
    gradInputSize,                                                             \
    out_n_stride,                                                              \
    in_n_stride,                                                               \
    kernel_h,                                                                  \
    kernel_w,                                                                  \
    stride_h,                                                                  \
    stride_w,                                                                  \
    pad_h,                                                                     \
    pad_w,                                                                     \
    dilation_h,                                                                \
    dilation_w)                                                                \
  {                                                                            \
    using accscalar_t = at::acc_type_device<scalar_t, kXPU>;                   \
    using vec_t = memory::aligned_vector<scalar_t, vec_size>;                  \
    const vec_t* grad_output_vec = reinterpret_cast<const vec_t*>(gradOutput); \
    vec_t* grad_input_vec = reinterpret_cast<vec_t*>(gradInput);               \
    sycl_kernel_submit<max_pool2d_backward_channel_last_vec_kernel_impl<       \
        scalar_t,                                                              \
        accscalar_t,                                                           \
        vec_t,                                                                 \
        vec_size,                                                              \
        index_t>>(                                                             \
        num_wg * wg_size,                                                      \
        wg_size,                                                               \
        queue,                                                                 \
        0,                                                                     \
        grad_input_vec,                                                        \
        grad_output_vec,                                                       \
        indices,                                                               \
        numPlane,                                                              \
        gradInputSizeW,                                                        \
        gradOutputSizeH,                                                       \
        gradOutputSizeW,                                                       \
        gradInputSize,                                                         \
        out_n_stride,                                                          \
        in_n_stride,                                                           \
        kernel_h,                                                              \
        kernel_w,                                                              \
        stride_h,                                                              \
        stride_w,                                                              \
        pad_h,                                                                 \
        pad_w,                                                                 \
        dilation_h,                                                            \
        dilation_w);                                                           \
  }

template <typename scalar_t, bool is_channels_last, typename index_t = int>
void launch_max_pool2d_backward_kernel(
    scalar_t* gradInput,
    const scalar_t* gradOutput,
    const int64_t* indices,
    index_t numBatch,
    index_t numPlane,
    index_t gradInputSizeH,
    index_t gradInputSizeW,
    index_t gradOutputSizeH,
    index_t gradOutputSizeW,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w) {
  int64_t gradInputSize = numBatch * numPlane * gradInputSizeH * gradInputSizeW;
  auto out_cf_c_stride = gradOutputSizeH * gradOutputSizeW;
  auto in_cf_c_stride = gradInputSizeH * gradInputSizeW;
  auto out_n_stride = numPlane * out_cf_c_stride;
  auto in_n_stride = numPlane * in_cf_c_stride;

#ifndef XPU_ALLOW_UNDETERMINISTIC
  // [Deterministic Note]

  // By default, we disable the un-derterministic path in this kernel,
  // so that we make sure there will no side-effect with the accuracy.
  // In the future, we will re-enable the un-deterministic path to improve
  // performance.
  //
  // The background of this is that we found this kernel has different behavior
  // with CUDA in alexnet To avoid future problem, we decided to always use
  // deterministic path.

  int vec_size = 1;
  int thread_slots = at::xpu::getDeviceHWThreads();
  int num_sub_wg;
  int64_t wg_size = at::xpu::getDeviceMaxWorkGroupSize();
  int64_t num_wg;
  if constexpr (is_channels_last) {
    for (vec_size = std::min(
             8, memory::can_vectorize_up_to<scalar_t>((char*)gradOutput));
         vec_size >= 1;
         vec_size /= 2) {
      if (numPlane % vec_size != 0) {
        continue;
      }
      num_sub_wg =
          gradInputSize / vec_size / at::xpu::getDeviceMaxSubGroupSize();
      if (2 * num_sub_wg > thread_slots) {
        int total_thread = gradInputSize / vec_size;
        num_wg = (total_thread + wg_size - 1) / wg_size;
        break;
      }
    }
    switch (vec_size) {
      case 8:
        LAUNCH_MAXPOOL_BACKWARD_CHANNEL_LAST_VEC(
            scalar_t,
            8,
            index_t,
            num_wg,
            wg_size,
            at::xpu::getCurrentXPUStream(),
            gradInput,
            gradOutput,
            indices,
            numPlane,
            gradInputSizeW,
            gradOutputSizeH,
            gradOutputSizeW,
            gradInputSize,
            out_n_stride,
            in_n_stride,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w);
        return;
      case 4:
        LAUNCH_MAXPOOL_BACKWARD_CHANNEL_LAST_VEC(
            scalar_t,
            4,
            index_t,
            num_wg,
            wg_size,
            at::xpu::getCurrentXPUStream(),
            gradInput,
            gradOutput,
            indices,
            numPlane,
            gradInputSizeW,
            gradOutputSizeH,
            gradOutputSizeW,
            gradInputSize,
            out_n_stride,
            in_n_stride,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w);
        return;
      case 2:
        LAUNCH_MAXPOOL_BACKWARD_CHANNEL_LAST_VEC(
            scalar_t,
            2,
            index_t,
            num_wg,
            wg_size,
            at::xpu::getCurrentXPUStream(),
            gradInput,
            gradOutput,
            indices,
            numPlane,
            gradInputSizeW,
            gradOutputSizeH,
            gradOutputSizeW,
            gradInputSize,
            out_n_stride,
            in_n_stride,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w);
        return;
      default:
        break;
    };
  }
  using accscalar_t = at::acc_type_device<scalar_t, kXPU>;
  constexpr auto kptr = max_pool2d_backward_deterministic_kernel_impl<
      scalar_t,
      accscalar_t,
      is_channels_last,
      index_t>;
  BatchKernelConfig cfg = BatchKernelConfig::make_config<kptr>(
      1, gradInputSize, 1, 1, true, {BatchKernelConfig::Policy::pAdaptive});

  sycl_kernel_submit<kptr>(
      cfg.global_size(),
      cfg.group_size(),
      at::xpu::getCurrentXPUStream(),
      0,
      gradInput,
      gradOutput,
      indices,
      numPlane,
      gradInputSizeW,
      gradOutputSizeH,
      gradOutputSizeW,
      out_cf_c_stride,
      in_cf_c_stride,
      out_n_stride,
      in_n_stride,
      kernel_h,
      kernel_w,
      stride_h,
      stride_w,
      pad_h,
      pad_w,
      dilation_h,
      dilation_w,
      cfg);
#else
  int64_t gradOutputSize =
      numBatch * numPlane * gradOutputSizeH * gradOutputSizeW;
  constexpr auto kptr =
      max_pool2d_backward_kernel_impl<scalar_t, is_channels_last, index_t>;

  BatchKernelConfig cfg = BatchKernelConfig::make_config<kptr>(
      1, gradOutputSize, 1, 1, true, {BatchKernelConfig::Policy::pAdaptive});

  sycl_kernel_submit<kptr>(
      cfg.global_size(),
      cfg.group_size(),
      at::xpu::getCurrentXPUStream(),
      0,
      gradInput,
      gradOutput,
      indices,
      numPlane,
      out_cf_c_stride,
      in_cf_c_stride,
      out_n_stride,
      in_n_stride,
      cfg);
#endif
}

namespace {
using HalfPair = memory::aligned_vector<c10::Half, 2>;
using IndexPair = memory::aligned_vector<int64_t, 2>;

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void max_pool2d_sample_pairs_kernel(
    const HalfPair* RESTRICT input,
    HalfPair* RESTRICT output,
    IndexPair* RESTRICT indices,
    uint32_t count,
    uint32_t height,
    uint32_t width,
    at::detail::IntDivider<uint32_t> pairs,
    at::detail::IntDivider<uint32_t> columns,
    at::detail::IntDivider<uint32_t> rows) {
  const auto index =
      syclext::this_work_item::get_nd_item<1>().get_global_linear_id();
  if (index >= count) {
    return;
  }
  const auto pixel = pairs.divmod(index);
  const auto row = columns.divmod(pixel.div);
  const auto batch = rows.divmod(row.div);
  const int64_t spatial = 2 * (batch.mod * width + row.mod);
  const auto source = (batch.div * height * width + spatial) * pairs.divisor;
  output[index] = input[source + pixel.mod];
  indices[index] = {{spatial, spatial}};
}
} // namespace

void max_pool2d_with_indices_kernel(
    const Tensor& input_,
    IntArrayRef kernel_size,
    IntArrayRef stride,
    IntArrayRef padding,
    IntArrayRef dilation,
    bool ceil_mode,
    const Tensor& output,
    const Tensor& indices) {
  TensorArg output_arg{output, "output", 1};
  TensorArg indices_arg{indices, "indices", 2};
  TensorArg input_arg{input_, "input_", 3};

  checkAllSameGPU(__func__, {output_arg, indices_arg, input_arg});
  if (output.numel() == 0) {
    return;
  }

  auto memory_format = input_.suggest_memory_format();
  Tensor input = input_.contiguous(memory_format);

  const int kH = c10::safe_conv<int>(kernel_size[0], "int");
  const int kW =
      kernel_size.size() == 1 ? kH : c10::safe_conv<int>(kernel_size[1], "int");

  const int dH = stride.empty() ? kH : c10::safe_conv<int>(stride[0], "int");
  const int dW = stride.empty() ? kW
      : stride.size() == 1      ? dH
                                : c10::safe_conv<int>(stride[1], "int");

  const int padH = c10::safe_conv<int>(padding[0], "int");
  const int padW =
      padding.size() == 1 ? padH : c10::safe_conv<int>(padding[1], "int");

  const int dilationH = c10::safe_conv<int>(dilation[0], "int");
  const int dilationW = dilation.size() == 1
      ? dilationH
      : c10::safe_conv<int>(dilation[1], "int");

  const int64_t nbatch = input_.ndimension() == 4 ? input_.size(-4) : 1;
  const int64_t nInputPlane = input_.size(-3);
  const int64_t inputHeight = input_.size(-2);
  const int64_t inputWidth = input_.size(-1);

  const int64_t outputHeight = output.size(-2);
  const int64_t outputWidth = output.size(-1);

  if (kH == 1 && kW == 1 && dH == 2 && dW == 2 && !padH && !padW &&
      dilationH == 1 && dilationW == 1 && !ceil_mode && input_.dim() == 4 &&
      memory_format == MemoryFormat::ChannelsLast &&
      input_.scalar_type() == kHalf && nInputPlane % 2 == 0 &&
      input_.numel() <= INT_MAX && input_.is_contiguous(memory_format) &&
      output.is_contiguous(memory_format) &&
      indices.is_contiguous(memory_format) && !input_.is_alias_of(output) &&
      !input_.is_alias_of(indices) && !output.is_alias_of(indices) &&
      reinterpret_cast<uintptr_t>(input.const_data_ptr()) % alignof(HalfPair) ==
          0 &&
      reinterpret_cast<uintptr_t>(output.const_data_ptr()) %
              alignof(HalfPair) ==
          0 &&
      reinterpret_cast<uintptr_t>(indices.const_data_ptr()) %
              alignof(IndexPair) ==
          0) {
    constexpr auto kernel = max_pool2d_sample_pairs_kernel;
    const uint32_t count = output.numel() / 2;
    const auto group =
        at::xpu::getKernelMaxWorkGroupSize<kernel>(input.get_device());
    sycl_kernel_submit<kernel>(
        ((count + group - 1) / group) * group,
        group,
        at::xpu::getCurrentXPUStream(),
        0,
        reinterpret_cast<const HalfPair*>(input.const_data_ptr<c10::Half>()),
        reinterpret_cast<HalfPair*>(output.mutable_data_ptr<c10::Half>()),
        reinterpret_cast<IndexPair*>(indices.mutable_data_ptr<int64_t>()),
        count,
        static_cast<uint32_t>(inputHeight),
        static_cast<uint32_t>(inputWidth),
        at::detail::IntDivider<uint32_t>(nInputPlane / 2),
        at::detail::IntDivider<uint32_t>(outputWidth),
        at::detail::IntDivider<uint32_t>(outputHeight));
    return;
  }

  const int64_t in_stride_n = input_.ndimension() == 4 ? input.stride(-4) : 0;
  const int64_t in_stride_c = input.stride(-3);
  const int64_t in_stride_h = input.stride(-2);
  const int64_t in_stride_w = input.stride(-1);

  AT_DISPATCH_FLOATING_TYPES_AND2(
      kHalf, kBFloat16, input.scalar_type(), "max_pool2d_xpu", [&] {
        switch (memory_format) {
          case MemoryFormat::ChannelsLast: {
            bool use_int32 = can_use_int32_nhwc(
                nbatch,
                nInputPlane,
                inputHeight,
                inputWidth,
                outputHeight,
                outputWidth,
                in_stride_n,
                in_stride_c,
                in_stride_h,
                in_stride_w);
            if (use_int32) {
              launch_max_pool2d_kernel<scalar_t, true, int32_t>(
                  output.mutable_data_ptr<scalar_t>(),
                  indices.mutable_data_ptr<int64_t>(),
                  input.const_data_ptr<scalar_t>(),
                  static_cast<int32_t>(nbatch),
                  static_cast<int32_t>(nInputPlane),
                  static_cast<int32_t>(inputHeight),
                  static_cast<int32_t>(inputWidth),
                  static_cast<int32_t>(outputHeight),
                  static_cast<int32_t>(outputWidth),
                  kH,
                  kW,
                  dH,
                  dW,
                  padH,
                  padW,
                  dilationH,
                  dilationW);
            } else {
              launch_max_pool2d_kernel<scalar_t, true, int64_t>(
                  output.mutable_data_ptr<scalar_t>(),
                  indices.mutable_data_ptr<int64_t>(),
                  input.const_data_ptr<scalar_t>(),
                  nbatch,
                  nInputPlane,
                  inputHeight,
                  inputWidth,
                  outputHeight,
                  outputWidth,
                  kH,
                  kW,
                  dH,
                  dW,
                  padH,
                  padW,
                  dilationH,
                  dilationW);
            }
            break;
          }
          case MemoryFormat::Contiguous: {
            bool use_int32 = can_use_int32_nchw(
                nbatch,
                nInputPlane,
                inputHeight,
                inputWidth,
                outputHeight,
                outputWidth);
            if (use_int32) {
              launch_max_pool2d_kernel<scalar_t, false, int32_t>(
                  output.mutable_data_ptr<scalar_t>(),
                  indices.mutable_data_ptr<int64_t>(),
                  input.const_data_ptr<scalar_t>(),
                  static_cast<int32_t>(nbatch),
                  static_cast<int32_t>(nInputPlane),
                  static_cast<int32_t>(inputHeight),
                  static_cast<int32_t>(inputWidth),
                  static_cast<int32_t>(outputHeight),
                  static_cast<int32_t>(outputWidth),
                  kH,
                  kW,
                  dH,
                  dW,
                  padH,
                  padW,
                  dilationH,
                  dilationW);
            } else {
              launch_max_pool2d_kernel<scalar_t, false, int64_t>(
                  output.mutable_data_ptr<scalar_t>(),
                  indices.mutable_data_ptr<int64_t>(),
                  input.const_data_ptr<scalar_t>(),
                  nbatch,
                  nInputPlane,
                  inputHeight,
                  inputWidth,
                  outputHeight,
                  outputWidth,
                  kH,
                  kW,
                  dH,
                  dW,
                  padH,
                  padW,
                  dilationH,
                  dilationW);
            }
            break;
          }
          default:
            TORCH_CHECK(
                false,
                "Unsupported memory format. Supports only ChannelsLast, Contiguous");
        }
      });
}

namespace {
template <typename scalar_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void max_pool2d_nonoverlap_kernel(
    const scalar_t* RESTRICT grad,
    const int64_t* RESTRICT indices,
    scalar_t* RESTRICT out,
    uint32_t count,
    at::detail::IntDivider<uint32_t> channels,
    at::detail::IntDivider<uint32_t> plane,
    at::detail::IntDivider<uint32_t> columns) {
  const auto index =
      syclext::this_work_item::get_nd_item<1>().get_global_linear_id();
  if (index >= count) {
    return;
  }
  const auto pixel = channels.divmod(index);
  const auto batch = plane.divmod(pixel.div);
  const auto row = columns.divmod(batch.mod);
  const uint32_t width = 2 * columns.divisor;
  const uint32_t spatial = 2 * (row.div * width + row.mod);
  const auto selected = indices
      [(batch.div * channels.divisor + pixel.mod) * plane.divisor + batch.mod];
  const auto value = scalar_t(float(grad[index]) + 0.f);
  auto* block = out +
      (batch.div * plane.divisor * 4 + spatial) * channels.divisor + pixel.mod;
#pragma unroll
  for (int dy = 0; dy < 2; ++dy) {
#pragma unroll
    for (int dx = 0; dx < 2; ++dx) {
      const auto offset = dy * width + dx;
      block[offset * channels.divisor] =
          selected == spatial + offset ? value : scalar_t(0);
    }
  }
}
} // namespace

void max_pool2d_with_indices_backward_kernel(
    const Tensor& gradInput,
    const Tensor& gradOutput_,
    const Tensor& input_,
    const Tensor& indices_,
    IntArrayRef kernel_size,
    IntArrayRef stride,
    IntArrayRef padding,
    IntArrayRef dilation,
    bool ceil_mode) {
  TensorArg gradInput_arg{gradInput, "gradInput", 1};
  TensorArg gradOutput_arg{gradOutput_, "gradOutput", 2};
  TensorArg input_arg{input_, "input", 3};
  TensorArg indices_arg{indices_, "indices", 4};
  checkAllSameGPU(
      __func__, {gradInput_arg, gradOutput_arg, input_arg, indices_arg});

  auto memory_format = input_.suggest_memory_format();
  Tensor input = input_.contiguous(memory_format);

  const int kH = c10::safe_conv<int>(kernel_size[0], "int");
  const int kW =
      kernel_size.size() == 1 ? kH : c10::safe_conv<int>(kernel_size[1], "int");
  const int dH = stride.empty() ? kH : c10::safe_conv<int>(stride[0], "int");
  const int dW = stride.empty() ? kW
      : stride.size() == 1      ? dH
                                : c10::safe_conv<int>(stride[1], "int");
  const int padH = c10::safe_conv<int>(padding[0], "int");
  const int padW =
      padding.size() == 1 ? padH : c10::safe_conv<int>(padding[1], "int");
  const int dilationH = c10::safe_conv<int>(dilation[0], "int");
  const int dilationW = dilation.size() == 1
      ? dilationH
      : c10::safe_conv<int>(dilation[1], "int");

  /* sizes */
  const int64_t nbatch = input.ndimension() == 4 ? input.size(-4) : 1;
  const auto nInputPlane = input.size(-3);
  const auto inputHeight = input.size(-2);
  const auto inputWidth = input.size(-1);

  int64_t outputHeight = pooling_output_shape<int64_t>(
      inputHeight, kH, padH, dH, dilationH, ceil_mode);
  int64_t outputWidth = pooling_output_shape<int64_t>(
      inputWidth, kW, padW, dW, dilationW, ceil_mode);

  if (kH == 2 && kW == 2 && dH == 2 && dW == 2 && !padH && !padW &&
      dilationH == 1 && dilationW == 1 && !ceil_mode && input_.dim() == 4 &&
      inputHeight % 2 == 0 && inputWidth % 2 == 0 && input_.numel() &&
      input_.numel() <= INT_MAX &&
      memory_format == MemoryFormat::ChannelsLast &&
      (input.scalar_type() == kHalf || input.scalar_type() == kBFloat16) &&
      gradOutput_.scalar_type() == input.scalar_type() &&
      gradInput.scalar_type() == input.scalar_type() &&
      indices_.scalar_type() == kLong &&
      gradOutput_.is_contiguous(memory_format) &&
      gradInput.is_contiguous(memory_format) && indices_.is_contiguous() &&
      !indices_.is_contiguous(memory_format) &&
      gradInput.sizes() == input.sizes() &&
      indices_.sizes() == gradOutput_.sizes() &&
      gradOutput_.numel() == input.numel() / 4 &&
      !gradInput.is_alias_of(gradOutput_) && !gradInput.is_alias_of(indices_)) {
    const auto launch = [&]<typename scalar_t>() {
      constexpr auto kernel = max_pool2d_nonoverlap_kernel<scalar_t>;
      const uint32_t count = gradOutput_.numel();
      const auto group =
          at::xpu::getKernelMaxWorkGroupSize<kernel>(input.get_device());
      sycl_kernel_submit<kernel>(
          ((count + group - 1) / group) * group,
          group,
          at::xpu::getCurrentXPUStream(),
          0,
          gradOutput_.const_data_ptr<scalar_t>(),
          indices_.const_data_ptr<int64_t>(),
          gradInput.mutable_data_ptr<scalar_t>(),
          count,
          at::detail::IntDivider<uint32_t>(nInputPlane),
          at::detail::IntDivider<uint32_t>(outputHeight * outputWidth),
          at::detail::IntDivider<uint32_t>(outputWidth));
    };
    if (input.scalar_type() == kHalf) {
      launch.template operator()<c10::Half>();
    } else {
      launch.template operator()<c10::BFloat16>();
    }
    return;
  }

  Tensor gradOutput = gradOutput_.contiguous(memory_format);
  Tensor indices = indices_.contiguous(memory_format);
  gradInput.zero_();

  const int64_t in_stride_n = input.ndimension() == 4 ? input.stride(-4) : 0;
  const int64_t in_stride_c = input.stride(-3);
  const int64_t in_stride_h = input.stride(-2);
  const int64_t in_stride_w = input.stride(-1);

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      gradOutput.scalar_type(),
      "max_pool2d_backward_xpu",
      [&] {
        switch (memory_format) {
          case at::MemoryFormat::ChannelsLast: {
            bool use_int32 = can_use_int32_nhwc(
                nbatch,
                nInputPlane,
                inputHeight,
                inputWidth,
                outputHeight,
                outputWidth,
                in_stride_n,
                in_stride_c,
                in_stride_h,
                in_stride_w);
            if (use_int32) {
              launch_max_pool2d_backward_kernel<scalar_t, true, int32_t>(
                  gradInput.mutable_data_ptr<scalar_t>(),
                  gradOutput.const_data_ptr<scalar_t>(),
                  indices.const_data_ptr<int64_t>(),
                  static_cast<int32_t>(nbatch),
                  static_cast<int32_t>(nInputPlane),
                  static_cast<int32_t>(inputHeight),
                  static_cast<int32_t>(inputWidth),
                  static_cast<int32_t>(outputHeight),
                  static_cast<int32_t>(outputWidth),
                  kH,
                  kW,
                  dH,
                  dW,
                  padH,
                  padW,
                  dilationH,
                  dilationW);
            } else {
              launch_max_pool2d_backward_kernel<scalar_t, true, int64_t>(
                  gradInput.mutable_data_ptr<scalar_t>(),
                  gradOutput.const_data_ptr<scalar_t>(),
                  indices.const_data_ptr<int64_t>(),
                  nbatch,
                  nInputPlane,
                  inputHeight,
                  inputWidth,
                  outputHeight,
                  outputWidth,
                  kH,
                  kW,
                  dH,
                  dW,
                  padH,
                  padW,
                  dilationH,
                  dilationW);
            }
            break;
          }
          case at::MemoryFormat::Contiguous: {
            bool use_int32 = can_use_int32_nchw(
                nbatch,
                nInputPlane,
                inputHeight,
                inputWidth,
                outputHeight,
                outputWidth);
            if (use_int32) {
              launch_max_pool2d_backward_kernel<scalar_t, false, int32_t>(
                  gradInput.mutable_data_ptr<scalar_t>(),
                  gradOutput.const_data_ptr<scalar_t>(),
                  indices.const_data_ptr<int64_t>(),
                  static_cast<int32_t>(nbatch),
                  static_cast<int32_t>(nInputPlane),
                  static_cast<int32_t>(inputHeight),
                  static_cast<int32_t>(inputWidth),
                  static_cast<int32_t>(outputHeight),
                  static_cast<int32_t>(outputWidth),
                  kH,
                  kW,
                  dH,
                  dW,
                  padH,
                  padW,
                  dilationH,
                  dilationW);
            } else {
              launch_max_pool2d_backward_kernel<scalar_t, false, int64_t>(
                  gradInput.mutable_data_ptr<scalar_t>(),
                  gradOutput.const_data_ptr<scalar_t>(),
                  indices.const_data_ptr<int64_t>(),
                  nbatch,
                  nInputPlane,
                  inputHeight,
                  inputWidth,
                  outputHeight,
                  outputWidth,
                  kH,
                  kW,
                  dH,
                  dW,
                  padH,
                  padW,
                  dilationH,
                  dilationW);
            }
            break;
          }
          default:
            TORCH_CHECK(
                false,
                "Unsupported memory format. Supports only ChannelsLast, Contiguous");
        }
      });
}

} // namespace at::native::xpu
#undef LAUNCH_MAXPOOL_CHANNEL_LAST_VEC
#undef LAUNCH_MAXPOOL_BACKWARD_CHANNEL_LAST_VEC
// clang-format off
DISABLE_RETURN_TYPE_WARNING_END
// clang-format on
