/*
 * Copyright 2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#pragma once

#include <ATen/native/xpu/sycl/Loops.h>

namespace at::native::xpu {

template <typename T, int width, typename F>
class UnarySpanKernel;

// Assign one contiguous span to each lane. A two-half row can start at
// half alignment when the pitch is odd. Only dense spans use aligned vectors.
template <typename T, int width, typename F>
static void launch_unary_span(TensorIteratorBase& iter, F f) {
  using Pack = memory::aligned_vector<T, width>;
  const auto* input = static_cast<const T*>(iter.data_ptr(1));
  auto* output = static_cast<T*>(iter.data_ptr(0));
  const uint32_t pitch = width == 2 ? iter.strides(1)[1] / sizeof(T) : width;
  const uint32_t count = iter.numel() / width;
  const uint32_t wg = std::min<size_t>(
      512, at::xpu::getCurrentDeviceProperties()->max_work_group_size);
  const sycl::nd_range<1> range(((count + wg - 1) / wg) * wg, wg);
  getCurrentXPUStream().queue().parallel_for<UnarySpanKernel<T, width, F>>(
      range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        const uint32_t i = item.get_global_id(0);
        if (i >= count) {
          return;
        }
        Pack a;
        if constexpr (width == 2) {
          __builtin_memcpy(&a, input + i * pitch, sizeof(a));
        } else {
          a = reinterpret_cast<const Pack*>(input)[i];
        }
#pragma unroll
        for (int j = 0; j < width; ++j) {
          a.val[j] = f(a.val[j]);
        }
        if constexpr (width == 2) {
          __builtin_memcpy(output + i * width, &a, sizeof(a));
        } else {
          reinterpret_cast<Pack*>(output)[i] = a;
        }
      });
}

// Opt in only for same-type unary functors. Leave casts and other layouts
// to gpu_kernel, including its 32-bit splitting and small-launch policies.
template <typename T, typename F>
static void gpu_kernel_with_spans(TensorIteratorBase& iter, const F& f) {
  if constexpr (std::is_same_v<T, Half> || std::is_same_v<T, BFloat16>) {
    if (iter.dtype(0) == c10::CppTypeToScalarType<T>::value &&
        iter.dtype(1) == iter.dtype(0) && iter.numel() > 0 &&
        iter.can_use_32bit_indexing()) {
      if constexpr (std::is_same_v<T, Half>) {
        if (iter.ndim() == 2 && iter.shape()[0] == 2 &&
            iter.strides(1)[0] == 2 && iter.strides(1)[1] > 4 &&
            iter.strides(0)[0] == 2 && iter.strides(0)[1] == 4) {
          return launch_unary_span<T, 2>(iter, f);
        }
      }
      // Keep smaller inputs on the shared path (64 MiB minimum input).
      if (iter.is_contiguous() && iter.numel() >= (1 << 25) &&
          iter.numel() % 8 == 0 &&
          reinterpret_cast<uintptr_t>(iter.data_ptr(0)) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(iter.data_ptr(1)) % 16 == 0) {
        return launch_unary_span<T, 8>(iter, f);
      }
    }
  }
  gpu_kernel(iter, f);
}

} // namespace at::native::xpu
