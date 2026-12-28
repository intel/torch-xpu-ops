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
#include <ATen/TensorIterator.h>
#include <ATen/native/Lerp.h>

#include <ATen/native/xpu/sycl/Loops.h>

#include <ATen/native/xpu/sycl/LerpKernels.h>

namespace at::native::xpu {

template <typename scalar_t>
struct LerpTensorComplexFunctor {
  using opmath_t = at::opmath_type<scalar_t>;
  scalar_t operator()(scalar_t self_val, scalar_t end_val, scalar_t weight_val)
      const {
    return lerp(self_val, end_val, weight_val);
  }
};

template <typename scalar_t>
struct LerpTensorFunctor {
  scalar_t operator()(scalar_t self_val, scalar_t end_val, scalar_t weight_val)
      const {
    return lerp(self_val, end_val, weight_val);
  }
};

template <typename scalar_t>
struct LerpScalarComplexFunctor {
  using opmath_t = at::opmath_type<scalar_t>;
  scalar_t operator()(scalar_t self_val, scalar_t end_val) const {
    return lerp(self_val, end_val, weight_val_);
  }

  LerpScalarComplexFunctor(opmath_t weight_val) : weight_val_(weight_val) {}

 private:
  opmath_t weight_val_;
};

template <typename scalar_t>
struct LerpScalarFunctor {
  using opmath_t = at::opmath_type<scalar_t>;
  scalar_t operator()(scalar_t self_val, scalar_t end_val) const {
    return lerp(self_val, end_val, weight_val_);
  }

  LerpScalarFunctor(opmath_t weight_val) : weight_val_(weight_val) {}

 private:
  opmath_t weight_val_;
};

void lerp_scalar_kernel(
    at::TensorIteratorBase& iter,
    const c10::Scalar& weight);

void lerp_tensor_kernel(at::TensorIteratorBase& iter) {
  auto dtype = iter.common_dtype();
  if (at::isComplexType(dtype)) {
    AT_DISPATCH_V2(
        dtype,
        "lerp_xpu",
        AT_WRAP([&] {
          using opmath_t = at::opmath_type<scalar_t>;
          if (iter.is_cpu_scalar(3)) {
            auto weight_val = iter.scalar_value<opmath_t>(3);
            iter.remove_operand(3);
            return lerp_scalar_kernel(iter, weight_val);
          }
          gpu_kernel(iter, LerpTensorComplexFunctor<scalar_t>());
        }),
        kComplexFloat,
        kComplexDouble,
        kComplexHalf,
        kBComplex32);
  } else {
    AT_DISPATCH_V2(
        dtype,
        "lerp_xpu",
        AT_WRAP([&] {
          if (iter.is_cpu_scalar(3)) {
            auto weight_val = iter.scalar_value<scalar_t>(3);
            iter.remove_operand(3);
            return lerp_scalar_kernel(iter, weight_val);
          }
          gpu_kernel(iter, LerpTensorFunctor<scalar_t>());
        }),
        AT_EXPAND(AT_FLOATING_TYPES),
        at::ScalarType::Half,
        at::ScalarType::BFloat16);
  }
}

void lerp_scalar_kernel(
    at::TensorIteratorBase& iter,
    const c10::Scalar& weight) {
  auto dtype = iter.common_dtype();
  if (at::isComplexType(dtype)) {
    AT_DISPATCH_V2(
        dtype,
        "lerp_xpu",
        AT_WRAP([&] {
          using opmath_t = at::opmath_type<scalar_t>;
          auto weight_val = weight.to<opmath_t>();
          gpu_kernel(iter, LerpScalarComplexFunctor<scalar_t>(weight_val));
        }),
        kComplexFloat,
        kComplexDouble,
        kComplexHalf,
        kBComplex32);
  } else {
    AT_DISPATCH_V2(
        dtype,
        "lerp_xpu",
        AT_WRAP([&] {
          using opmath_t = at::opmath_type<scalar_t>;
          auto weight_val = weight.to<opmath_t>();
          gpu_kernel(iter, LerpScalarFunctor<scalar_t>(weight_val));
        }),
        AT_EXPAND(AT_FLOATING_TYPES),
        at::ScalarType::Half,
        at::ScalarType::BFloat16);
  }
}

} // namespace at::native::xpu
