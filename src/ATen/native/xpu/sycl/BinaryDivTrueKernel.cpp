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
#include <ATen/Dispatch_v2.h>
#include <ATen/OpMathType.h>
#include <ATen/native/TensorIterator.h>

#include <ATen/native/xpu/sycl/BinaryInternal.h>
#include <ATen/native/xpu/sycl/KernelUtils.h>
#include <ATen/native/xpu/sycl/Loops.h>

#include <ATen/native/xpu/sycl/BinaryKernels.h>

namespace at::native::xpu {

// A subgroup writes 32 adjacent 16-byte packs. Keep four such subgroups
// per group to spread short expanded rows over more groups on B70.
constexpr int kDivExpandSubgroup = 32;
constexpr int kDivExpandGroup = 4 * kDivExpandSubgroup;

template <typename T, typename F, int width>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<kDivExpandSubgroup>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void div_expand_kernel(
    const T* RESTRICT in,
    T* RESTRICT out,
    uint32_t row,
    at::detail::IntDivider<uint32_t> divider,
    uint32_t vectors,
    F f) {
  const auto item = syclext::this_work_item::get_nd_item<1>();
  using vec_t = memory::aligned_vector<T, width>;
  auto* RESTRICT output = reinterpret_cast<vec_t*>(out);
  XPU_KERNEL_LOOP_TYPE(item, index, vectors, uint32_t) {
    // A complete vector spans at most two contiguous input values.
    const auto pos = divider.divmod(index * width);
    const uint32_t remaining = row - pos.mod;
    const T a = f(in[pos.div]);
    const T b = remaining < width ? f(in[pos.div + 1]) : a;
    vec_t result;
#pragma unroll
    for (int i = 0; i < width; ++i) {
      result.val[i] = i < remaining ? a : b;
    }
    output[index] = result;
  }
}

template <typename T, typename F>
static bool try_div_expand(TensorIteratorBase& iter, F f) {
  constexpr int store_bytes = 16;
  constexpr int width = store_bytes / sizeof(T);
  if (iter.numel() == 0 || iter.ndim() != 2 || iter.shape()[0] < width ||
      iter.strides(1)[0] != 0 || iter.strides(1)[1] != sizeof(T) ||
      iter.dtype(0) != iter.common_dtype() ||
      iter.dtype(1) != iter.common_dtype() || !iter.can_use_32bit_indexing() ||
      !has_dense_output(iter, sizeof(T)) || iter.numel() % width != 0) {
    return false;
  }
  auto* out = static_cast<T*>(iter.data_ptr(0));
  const auto* in = static_cast<const T*>(iter.data_ptr(1));
  const auto begin = reinterpret_cast<uintptr_t>(in);
  if (reinterpret_cast<uintptr_t>(out) % store_bytes != 0 ||
      overlaps_dense_output(
          iter, out, begin, begin + iter.shape()[1] * sizeof(T))) {
    return false;
  }

  const uint32_t row = iter.shape()[0];
  const auto divider = at::detail::IntDivider<uint32_t>(row);
  const uint32_t vectors = iter.numel() / width;
  const auto groups = xpuKernelLoopGroupRange(vectors, kDivExpandGroup);
  sycl_kernel_submit<div_expand_kernel<T, F, width>>(
      groups * kDivExpandGroup,
      kDivExpandGroup,
      getCurrentXPUStream(),
      0,
      in,
      out,
      row,
      divider,
      vectors,
      f);
  return true;
}

void div_true_kernel(TensorIteratorBase& iter) {
  auto common_dtype = iter.common_dtype();
  if (iter.common_dtype() == kComplexHalf) {
    using scalar_t = c10::complex<at::Half>;
    using opmath_t = at::opmath_type<scalar_t>;
    opmath_gpu_kernel_with_scalars<scalar_t>(iter, DivFunctor<opmath_t>());
    return;
  }
  if (iter.common_dtype() == kBComplex32) {
    using scalar_t = c10::complex<at::BFloat16>;
    using opmath_t = at::opmath_type<scalar_t>;
    opmath_gpu_kernel_with_scalars<scalar_t>(iter, DivFunctor<opmath_t>());
    return;
  }
  if (iter.is_cpu_scalar(2)) {
    AT_DISPATCH_V2(
        common_dtype,
        "div_true_xpu",
        AT_WRAP([&]() {
          using opmath_t = at::opmath_type<scalar_t>;
          auto inv_b = opmath_t(1.0) / iter.scalar_value<opmath_t>(2);
          iter.remove_operand(2);
          auto f =
              BUnaryFunctor<scalar_t, scalar_t, scalar_t, MulFunctor<opmath_t>>(
                  MulFunctor<opmath_t>(), inv_b);
          if constexpr (
              std::is_same_v<scalar_t, at::BFloat16> ||
              std::is_same_v<scalar_t, float>) {
            if (try_div_expand<scalar_t>(iter, f)) {
              return;
            }
          }
          gpu_kernel(iter, f);
        }),
        AT_EXPAND(AT_FLOATING_TYPES),
        AT_EXPAND(AT_COMPLEX_TYPES),
        kHalf,
        kBFloat16);
  } else {
    AT_DISPATCH_V2(
        common_dtype,
        "div_true_xpu",
        AT_WRAP([&]() {
          DivFunctor<scalar_t> f;
          gpu_kernel_with_scalars(iter, f);
        }),
        AT_EXPAND(AT_FLOATING_TYPES),
        AT_EXPAND(AT_COMPLEX_TYPES),
        kHalf,
        kBFloat16);
  }
}

} // namespace at::native::xpu
