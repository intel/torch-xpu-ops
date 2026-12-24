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
#include <ATen/native/TensorIterator.h>
#include <c10/core/ScalarType.h>

#include <ATen/native/xpu/sycl/Loops.h>

#include <ATen/native/xpu/sycl/UnaryGeometricCosKernel.h>

namespace at::native::xpu {

template <typename scalar_t>
struct CosFunctor {
  scalar_t operator()(const scalar_t a) const {
    if constexpr (c10::is_complex<scalar_t>::value) {
      return std::cos(a);
    } else {
      using opmath_t = at::opmath_type<scalar_t>;
      return sycl::cos(static_cast<opmath_t>(a));
    }
  }
};

void cos_kernel(TensorIteratorBase& iter) {
  auto common_dtype = iter.common_dtype();
  if (at::isComplexType(common_dtype)) {
    AT_DISPATCH_V2(
        common_dtype,
        "cos_xpu",
        AT_WRAP([&]() {
          using opmath_t = at::opmath_type<scalar_t>;
          gpu_kernel(iter, CosFunctor<opmath_t>());
        }),
        AT_EXPAND(AT_COMPLEX_TYPES),
        kComplexHalf,
        kBComplex32);
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        ScalarType::Half, ScalarType::BFloat16, common_dtype, "cos_xpu", [&]() {
          gpu_kernel(iter, CosFunctor<scalar_t>());
        });
  }
}

} // namespace at::native::xpu
