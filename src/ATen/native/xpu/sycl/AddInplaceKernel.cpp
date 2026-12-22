/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#include <ATen/native/xpu/sycl/BinaryKernels.h>
#include <ATen/native/xpu/sycl/MemoryAccess.h>
#include <c10/xpu/XPUStream.h>

namespace at::native::xpu {
namespace {

constexpr int kWidth = 8;

template <typename T, bool scalar_rhs>
struct PackedAddInplaceKernel {
  using Pack = memory::aligned_vector<T, kWidth>;
  Pack* self;
  const T* other;

  void operator()(sycl::nd_item<1> item) const {
    const uint32_t i = item.get_global_linear_id();
    auto values = self[i];
    Pack rhs;
    if constexpr (scalar_rhs) {
      rhs.val[0] = *other;
    } else {
      rhs = reinterpret_cast<const Pack*>(other)[i];
    }
#pragma unroll
    for (int j = 0; j < kWidth; ++j) {
      values.val[j] = T(float(values.val[j]) + float(rhs.val[scalar_rhs ? 0 : j]));
    }
    self[i] = values;
  }
};

template <typename T, bool scalar_rhs>
bool launch(const TensorIteratorBase& iter) {
  using Kernel = PackedAddInplaceKernel<T, scalar_rhs>;
  // A smaller group lets short broadcasts use the same full-vector loop.
  constexpr size_t group = scalar_rhs ? 32 : 256;
  if (iter.numel() % (kWidth * group) != 0) {
    return false;
  }
  c10::xpu::getCurrentXPUStream().queue().parallel_for(
      sycl::nd_range<1>(iter.numel() / kWidth, group),
      Kernel{static_cast<typename Kernel::Pack*>(iter.data_ptr(0)),
             static_cast<const T*>(iter.data_ptr(2))});
  return true;
}

} // namespace

bool try_packed_add_inplace(const TensorIteratorBase& iter) {
  constexpr int bytes = sizeof(Half);
  constexpr int alignment = kWidth * bytes;
  const auto dtype = iter.dtype(0);
  if ((dtype != kHalf && dtype != kBFloat16) || iter.ndim() != 1 ||
      iter.numel() <= 0 || iter.numel() > INT32_MAX ||
      iter.dtype(1) != dtype || iter.dtype(2) != dtype ||
      iter.device(2) != iter.device(0) || iter.data_ptr(0) != iter.data_ptr(1) ||
      iter.strides(0)[0] != bytes || iter.strides(1)[0] != bytes) {
    return false;
  }

  const auto lhs = reinterpret_cast<uintptr_t>(iter.data_ptr(0));
  const auto rhs = reinterpret_cast<uintptr_t>(iter.data_ptr(2));
  const bool scalar = iter.strides(2)[0] == 0;
  if (lhs % alignment || (!scalar && (iter.strides(2)[0] != bytes ||
                                      rhs % alignment))) {
    return false;
  }
  // A broadcast value within self could be overwritten by another group.
  const uintptr_t size = iter.numel() * bytes;
  if (lhs <= rhs ? rhs - lhs < size : lhs - rhs < (scalar ? bytes : size)) {
    return false;
  }

  if (dtype == kHalf) {
    return scalar ? launch<Half, true>(iter) : launch<Half, false>(iter);
  }
  return scalar ? launch<BFloat16, true>(iter) : launch<BFloat16, false>(iter);
}

} // namespace at::native::xpu
