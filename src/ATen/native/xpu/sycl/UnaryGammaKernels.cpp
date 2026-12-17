/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#include <ATen/Dispatch.h>
#include <ATen/native/Math.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/xpu/sycl/CopyKernel.h>
#include <ATen/native/xpu/sycl/Loops.h>
#include <ATen/native/xpu/sycl/MathExtensions.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/ScalarType.h>
#include <comm/SYCLContext.h>

#include <ATen/native/xpu/sycl/UnaryGammaKernels.h>

namespace at::native::xpu {

template <typename scalar_t, bool USE_FP64_PI>
struct DigammaFunctor {
  scalar_t operator()(scalar_t a) const {
    if constexpr (USE_FP64_PI) {
      return calc_digamma<scalar_t, double>(a);
    } else {
      using pi_t = at::acc_type_device<scalar_t, kXPU>;
      return calc_digamma<scalar_t, pi_t>(a);
    }
  }
};

void digamma_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      iter.common_dtype(),
      "digamma_xpu",
      [&]() {
        if (at::xpu::getCurrentDeviceProperties()->has_fp64) {
          gpu_kernel(iter, DigammaFunctor<scalar_t, true>());
        } else {
          gpu_kernel(iter, DigammaFunctor<scalar_t, false>());
        }
      });
}

template <typename scalar_t>
struct TrigammaFunctor {
  scalar_t operator()(scalar_t a) const {
    using opmath_t = at::opmath_type<scalar_t>;
    return static_cast<scalar_t>(trigamma(static_cast<opmath_t>(a)));
  }
};

void trigamma_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      iter.common_dtype(),
      "trigamma_xpu",
      [&]() { gpu_kernel(iter, TrigammaFunctor<scalar_t>()); });
}

template <typename scalar_t, bool USE_FP64>
struct PolygammaFunctor {
  scalar_t operator()(scalar_t a) const {
    // Avoid rounding zeta() to half before scaling by n!, which can overflow.
    using opmath_t = at::opmath_type<scalar_t>;
    if constexpr (USE_FP64) {
      // Match the CPU/scipy reference exactly: Cephes zeta() accumulates in
      // double on the CPU path, so float accumulation on XPU lands a few
      // elements on the other side of an fp16 rounding boundary.
      return static_cast<scalar_t>(calc_polygamma<double, false>(
          static_cast<double>(a), static_cast<int>(n_)));
    } else {
      return static_cast<scalar_t>(calc_polygamma<opmath_t, true>(
          static_cast<opmath_t>(a), static_cast<int>(n_)));
    }
  }
  PolygammaFunctor(const int64_t n) : n_(n) {}

 private:
  int64_t n_;
};

void polygamma_kernel(TensorIteratorBase& iter, int64_t n) {
  if (n == 0) {
    digamma_kernel(iter);
  } else if (n == 1) {
    trigamma_kernel(iter);
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        iter.common_dtype(),
        "polygamma_xpu",
        [&]() {
          if (at::xpu::getCurrentDeviceProperties()->has_fp64) {
            gpu_kernel(iter, PolygammaFunctor<scalar_t, true>(n));
          } else {
            gpu_kernel(iter, PolygammaFunctor<scalar_t, false>(n));
          }
        });
  }
}

template <typename scalar_t>
struct LgammaFunctor {
  scalar_t operator()(scalar_t a) const {
    using opmath_t = at::opmath_type<scalar_t>;
    return sycl::lgamma(static_cast<opmath_t>(a));
  }
};

void lgamma_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      iter.common_dtype(),
      "lgamma_xpu",
      [&]() { gpu_kernel(iter, LgammaFunctor<scalar_t>()); });
}

} // namespace at::native::xpu
