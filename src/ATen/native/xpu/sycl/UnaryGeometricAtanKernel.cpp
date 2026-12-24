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

#include <ATen/Dispatch.h>
#include <ATen/Dispatch_v2.h>
#include <ATen/OpMathType.h>

#include <ATen/native/xpu/sycl/Loops.h>

#include <ATen/native/xpu/sycl/UnaryGeometricAtanKernel.h>

namespace at::native::xpu {

template <typename scalar_t>
struct AtanComplexFunctor {
  using opmath_t = at::opmath_type<scalar_t>;
  scalar_t operator()(const scalar_t a) const {
    return std::atan(static_cast<opmath_t>(a));
  }
};

template <typename scalar_t>
struct AtanFunctor {
  scalar_t operator()(const scalar_t a) const {
    if constexpr (c10::is_complex<scalar_t>::value) {
      return std::atan(a);
    } else {
      using opmath_t = at::opmath_type<scalar_t>;
      return sycl::atan(static_cast<opmath_t>(a));
    }
  }
};

void atan_kernel(TensorIteratorBase& iter) {
  auto common_dtype = iter.common_dtype();
  if (at::isComplexType(common_dtype)) {
    AT_DISPATCH_V2(
        common_dtype,
        "atan_xpu",
        AT_WRAP([&]() { gpu_kernel(iter, AtanComplexFunctor<scalar_t>()); }),
        AT_EXPAND(AT_COMPLEX_TYPES),
        kComplexHalf,
        kBComplex32);
  } else {
    AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2(
        ScalarType::Half,
        ScalarType::BFloat16,
        common_dtype,
        "atan_xpu",
        [&]() { gpu_kernel(iter, AtanFunctor<scalar_t>()); });
  }
}

} // namespace at::native::xpu
