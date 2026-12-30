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
#include <ATen/NumericUtils.h>
#include <ATen/OpMathType.h>
#include <ATen/native/Activation.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/xpu/sycl/Loops.h>

#include <ATen/native/xpu/sycl/ActivationThresholdKernel.h>

namespace at {
namespace native {
namespace xpu {

template <typename scalar_t>
struct ThresholdFunctor {
  using opmath_t = at::opmath_type<scalar_t>;

  scalar_t operator()(scalar_t x, scalar_t other) const {
    return static_cast<opmath_t>(x) <= threshold_ ? value_ : other;
  }

  ThresholdFunctor(opmath_t threshold, scalar_t value)
      : threshold_(threshold), value_(value) {}

 private:
  opmath_t threshold_;
  scalar_t value_;
};

void threshold_kernel(
    TensorIteratorBase& iter,
    const Scalar& threshold,
    const Scalar& value) {
  AT_DISPATCH_ALL_TYPES_AND2(
      kHalf, kBFloat16, iter.dtype(), "threshold_xpu", [&]() {
        using opmath_t = at::opmath_type<scalar_t>;
        gpu_kernel_with_scalars(
            iter,
            ThresholdFunctor<scalar_t>(
                threshold.to<opmath_t>(), value.to<scalar_t>()));
      });
}

} // namespace xpu
} // namespace native
} // namespace at
