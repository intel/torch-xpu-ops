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
#include <ATen/native/xpu/sycl/BinaryKernels.h>
#include <ATen/native/xpu/sycl/KernelUtils.h>
#include <ATen/native/xpu/sycl/MemoryAccess.h>
#include <comm/SYCLContext.h>

namespace at::native::xpu {
constexpr int kWidth = 8;

template <typename T, bool scalar_rhs>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void packed_add_inplace_kernel(
    T* RESTRICT self,
    const T* RESTRICT other,
    int count) {
  using vec_t = memory::aligned_vector<T, kWidth>;
  auto* RESTRICT dst = reinterpret_cast<vec_t*>(self);
  const auto item = syclext::this_work_item::get_nd_item<1>();
  XPU_KERNEL_LOOP(item, i, count) {
    vec_t values = dst[i];
    vec_t rhs;
    if constexpr (scalar_rhs) {
      rhs.val[0] = *other;
    } else {
      const auto* RESTRICT src = reinterpret_cast<const vec_t*>(other);
      rhs = src[i];
    }
#pragma unroll
    for (int j = 0; j < kWidth; ++j) {
      values.val[j] =
          T(float(values.val[j]) + float(rhs.val[scalar_rhs ? 0 : j]));
    }
    dst[i] = values;
  }
}

template <typename T, bool scalar_rhs>
static bool launch_packed_add(const TensorIteratorBase& iter) {
  // A 256-item group streams 4 KiB per dense operand. A broadcast only
  // reads one RHS value, so let even a 256-element input fill a group.
  constexpr int group = scalar_rhs ? 32 : 256;
  if (iter.numel() % (kWidth * group) != 0) {
    return false;
  }
  const int count = iter.numel() / kWidth;
  const auto groups = xpuKernelLoopGroupRange(count, group);
  sycl_kernel_submit<packed_add_inplace_kernel<T, scalar_rhs>>(
      groups * group,
      group,
      getCurrentXPUStream(),
      0,
      static_cast<T*>(iter.data_ptr(0)),
      static_cast<const T*>(iter.data_ptr(2)),
      count);
  return true;
}

bool try_packed_add_inplace(const TensorIteratorBase& iter) {
  static_assert(sizeof(Half) == sizeof(BFloat16));
  constexpr int bytes = sizeof(Half);
  constexpr int alignment = kWidth * bytes;
  const auto dtype = iter.dtype(0);
  if ((dtype != kHalf && dtype != kBFloat16) || iter.ndim() != 1 ||
      iter.numel() <= 0 || iter.numel() > INT32_MAX || iter.dtype(1) != dtype ||
      iter.dtype(2) != dtype || iter.device(2) != iter.device(0) ||
      iter.data_ptr(0) != iter.data_ptr(1) || iter.strides(0)[0] != bytes ||
      iter.strides(1)[0] != bytes) {
    return false;
  }

  const auto lhs = reinterpret_cast<uintptr_t>(iter.data_ptr(0));
  const auto rhs = reinterpret_cast<uintptr_t>(iter.data_ptr(2));
  const bool scalar = iter.strides(2)[0] == 0;
  if (lhs % alignment ||
      (!scalar && (iter.strides(2)[0] != bytes || rhs % alignment))) {
    return false;
  }
  // A broadcast value within self could be overwritten by another group.
  const uintptr_t size = iter.numel() * bytes;
  if (lhs <= rhs ? rhs - lhs < size : lhs - rhs < (scalar ? bytes : size)) {
    return false;
  }

  if (dtype == kHalf) {
    return scalar ? launch_packed_add<Half, true>(iter)
                  : launch_packed_add<Half, false>(iter);
  }
  return scalar ? launch_packed_add<BFloat16, true>(iter)
                : launch_packed_add<BFloat16, false>(iter);
}

} // namespace at::native::xpu
