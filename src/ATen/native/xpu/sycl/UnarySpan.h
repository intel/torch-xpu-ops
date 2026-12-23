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

#include <ATen/native/xpu/sycl/KernelUtils.h>
#include <ATen/native/xpu/sycl/Loops.h>

namespace at::native::xpu {

// SIMD16 keeps the live pack of eight values per work-item small enough
// for the B70 exp path. Cap groups at 32 subgroups to limit the padded tail.
constexpr int kSpanSubgroup = 16;
constexpr int kSpanGroupLimit = 32 * kSpanSubgroup;

template <typename T, int width, typename F>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kSpanSubgroup>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
inline void unary_span_kernel(
    const T* RESTRICT input,
    T* RESTRICT output,
    uint32_t pitch,
    uint32_t count,
    F f) {
  using Pack = memory::aligned_vector<T, width>;
  const auto item = syclext::this_work_item::get_nd_item<1>();
  // Odd row pitches can leave pairs only half-aligned.
  XPU_KERNEL_LOOP_TYPE(item, i, count, uint32_t) {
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
  }
}

template <typename T, int width, typename F>
static void launch_unary_span(TensorIteratorBase& iter, F f) {
  const auto* input = static_cast<const T*>(iter.data_ptr(1));
  auto* output = static_cast<T*>(iter.data_ptr(0));
  const uint32_t pitch = width == 2 ? iter.strides(1)[1] / sizeof(T) : width;
  const uint32_t count = iter.numel() / width;
  const int wg =
      std::min<int>(kSpanGroupLimit, at::xpu::getDeviceMaxWorkGroupSize());
  const auto groups = xpuKernelLoopGroupRange(count, wg);
  sycl_kernel_submit<unary_span_kernel<T, width, F>>(
      groups * wg,
      wg,
      getCurrentXPUStream(),
      0,
      input,
      output,
      pitch,
      count,
      f);
}

// Opt in only for same-type unary functors. Leave casts and other layouts
// to gpu_kernel, including its 32-bit splitting and small-launch policies.
template <typename T, typename F>
static void gpu_kernel_with_spans(TensorIteratorBase& iter, const F& f) {
  if constexpr (std::is_same_v<T, Half> || std::is_same_v<T, BFloat16>) {
    if (iter.dtype(0) == c10::CppTypeToScalarType<T>::value &&
        iter.dtype(1) == iter.dtype(0) && iter.numel() > 0 &&
        iter.can_use_32bit_indexing() && iter.data_ptr(0) != iter.data_ptr(1)) {
      // Only FP16 pitched pairs have been measured on B70.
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
