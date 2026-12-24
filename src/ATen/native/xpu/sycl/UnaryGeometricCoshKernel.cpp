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

#include <ATen/native/xpu/sycl/UnaryGeometricCoshKernel.h>

namespace at::native::xpu {

template <typename scalar_t>
struct CoshComplexFunctor {
  using opmath_t = at::opmath_type<scalar_t>;
  scalar_t operator()(scalar_t a) const {
    return std::cosh(static_cast<opmath_t>(a));
  }
};

template <typename scalar_t>
struct CoshFunctor {
  scalar_t operator()(scalar_t a) const {
    using opmath_t = at::opmath_type<scalar_t>;
    return sycl::cosh(static_cast<opmath_t>(a));
  }
};

void cosh_kernel(TensorIteratorBase& iter) {
  auto common_dtype = iter.common_dtype();
  if (at::isComplexType(common_dtype)) {
    AT_DISPATCH_V2(
        common_dtype,
        "cosh_xpu",
        AT_WRAP([&]() { gpu_kernel(iter, CoshComplexFunctor<scalar_t>()); }),
        AT_EXPAND(AT_COMPLEX_TYPES),
        kComplexHalf,
        kBComplex32);
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        ScalarType::Half,
        ScalarType::BFloat16,
        common_dtype,
        "cosh_xpu",
        [&]() { gpu_kernel(iter, CoshFunctor<scalar_t>()); });
  }
}

} // namespace at::native::xpu
