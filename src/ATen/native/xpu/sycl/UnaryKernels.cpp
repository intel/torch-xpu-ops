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
#include <ATen/NumericUtils.h>
#include <ATen/OpMathType.h>
#include <ATen/core/Tensor.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/ops/nan_to_num_native.h>
#include <ATen/xpu/EmptyTensor.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/ScalarType.h>
#include <c10/util/complex.h>

#include <ATen/native/xpu/sycl/CopyKernel.h>
#include <ATen/native/xpu/sycl/Loops.h>
#include <comm/SYCLContext.h>

#define SYCL_EXT_ONEAPI_COMPLEX
#include <sycl/ext/oneapi/experimental/complex/complex.hpp>

#include <ATen/native/xpu/sycl/UnaryKernels.h>

namespace at::native::xpu {

template <typename scalar_t>
struct SqrtFunctor {
  scalar_t operator()(scalar_t a) const {
    if constexpr (c10::is_complex<scalar_t>::value) {
      return std::sqrt(a);
    } else {
      using opmath_t = at::opmath_type<scalar_t>;
      return sycl::sqrt(static_cast<opmath_t>(a));
    }
  }
};

template <typename scalar_t>
struct RsqrtFunctor {
  scalar_t operator()(scalar_t a) const {
    return sycl::rsqrt(float(a));
  }
};

template <>
struct RsqrtFunctor<double> {
  double operator()(double a) const {
    return sycl::rsqrt(a);
  }
};

template <typename T>
struct RsqrtFunctor<c10::complex<T>> {
  c10::complex<T> operator()(c10::complex<T> a) const {
    return c10::complex<T>(1.0, 0) /
        static_cast<c10::complex<T>>(
               std::sqrt(static_cast<std::complex<T>>(a)));
  }
};

template <typename scalar_t, typename acc_t = at::opmath_type<scalar_t>>
struct ExpFunctor {
  scalar_t operator()(scalar_t a) const {
    if constexpr (c10::is_complex<acc_t>::value) {
      // std::complex::exp on Windows/MSVC returns 0 instead of nan for
      // exp(finite + inf*i) if the real part exceeds some threshold;
      // the SYCL complex extension avoids this.
      using value_t = typename acc_t::value_type;
      const auto a_ = static_cast<acc_t>(a);
      namespace syclex = sycl::ext::oneapi::experimental;
      const syclex::complex<value_t> z(a_.real(), a_.imag());
      const auto e = syclex::exp(z);
      return acc_t(e.real(), e.imag());
    } else {
      return sycl::exp(static_cast<acc_t>(a));
    }
  }
};

template <typename scalar_t>
struct BitwiseNotFunctor {
  scalar_t operator()(scalar_t a) const {
    return ~a;
  }
};

template <>
struct BitwiseNotFunctor<bool> {
  bool operator()(bool a) const {
    return !a;
  }
};

void sqrt_kernel(TensorIteratorBase& iter) {
  auto common_dtype = iter.common_dtype();
  if (at::isComplexType(common_dtype)) {
    AT_DISPATCH_V2(
        common_dtype,
        "sqrt_xpu",
        AT_WRAP([&]() {
          using opmath_t = at::opmath_type<scalar_t>;
          gpu_kernel(iter, SqrtFunctor<opmath_t>());
        }),
        AT_EXPAND(AT_COMPLEX_TYPES),
        kComplexHalf,
        kBComplex32);
  } else {
    AT_DISPATCH_V2(
        common_dtype,
        "sqrt_xpu",
        AT_WRAP([&]() { gpu_kernel(iter, SqrtFunctor<scalar_t>()); }),
        AT_EXPAND(AT_FLOATING_TYPES),
        ScalarType::Half,
        ScalarType::BFloat16);
  }
}

void rsqrt_kernel(TensorIteratorBase& iter) {
  auto common_dtype = iter.common_dtype();
  if (at::isComplexType(common_dtype)) {
    AT_DISPATCH_V2(
        common_dtype,
        "rsqrt_xpu",
        AT_WRAP([&]() {
          using opmath_t = at::opmath_type<scalar_t>;
          gpu_kernel(iter, RsqrtFunctor<opmath_t>());
        }),
        AT_EXPAND(AT_COMPLEX_TYPES),
        kComplexHalf,
        kBComplex32);
  } else {
    AT_DISPATCH_V2(
        iter.common_dtype(),
        "rsqrt_xpu",
        AT_WRAP([&]() { gpu_kernel(iter, RsqrtFunctor<scalar_t>()); }),
        AT_EXPAND(AT_FLOATING_TYPES),
        ScalarType::BFloat16,
        ScalarType::Half);
  }
}

void bitwise_not_kernel(TensorIteratorBase& iter) {
  if (iter.dtype() == ScalarType::Bool) {
    gpu_kernel(iter, BitwiseNotFunctor<bool>());
  } else {
    AT_DISPATCH_INTEGRAL_TYPES(iter.dtype(), "bitwise_not_xpu", [&]() {
      gpu_kernel(iter, BitwiseNotFunctor<scalar_t>());
    });
  }
}

void exp_kernel(TensorIteratorBase& iter) {
  auto common_dtype = iter.common_dtype();
  if (at::isComplexType(common_dtype)) {
    AT_DISPATCH_V2(
        common_dtype,
        "exp_xpu",
        AT_WRAP([&]() {
          using opmath_t = at::opmath_type<scalar_t>;
          auto caller = ExpFunctor<scalar_t, opmath_t>();
          gpu_kernel(iter, caller);
        }),
        AT_EXPAND(AT_COMPLEX_TYPES),
        kComplexHalf,
        kBComplex32);
  } else {
    AT_DISPATCH_V2(
        common_dtype,
        "exp_xpu",
        AT_WRAP([&]() {
          auto caller = ExpFunctor<scalar_t>();
          gpu_kernel(iter, caller);
        }),
        AT_EXPAND(AT_FLOATING_TYPES),
        at::ScalarType::Half,
        at::ScalarType::BFloat16);
  }
}

template <typename scalar_t>
static inline scalar_t _nan_to_num_replace(
    scalar_t a,
    scalar_t nan_replacement,
    scalar_t pos_inf_replacement,
    scalar_t neg_inf_replacement) {
  return at::_isnan(a) ? nan_replacement
                       : (a == std::numeric_limits<scalar_t>::infinity()
                              ? pos_inf_replacement
                              : (a == -std::numeric_limits<scalar_t>::infinity()
                                     ? neg_inf_replacement
                                     : a));
}

template <typename scalar_t, typename value_t>
struct NanToNumComplexFunctor {
  scalar_t operator()(scalar_t a) const {
    value_t res_real = _nan_to_num_replace(
        a.real(), nan_replacement_, pos_inf_replacement_, neg_inf_replacement_);
    value_t res_imag = _nan_to_num_replace(
        a.imag(), nan_replacement_, pos_inf_replacement_, neg_inf_replacement_);
    return scalar_t(res_real, res_imag);
  }
  NanToNumComplexFunctor(
      value_t nan_replacement,
      value_t pos_inf_replacement,
      value_t neg_inf_replacement)
      : nan_replacement_(nan_replacement),
        pos_inf_replacement_(pos_inf_replacement),
        neg_inf_replacement_(neg_inf_replacement) {}

 private:
  value_t nan_replacement_;
  value_t pos_inf_replacement_;
  value_t neg_inf_replacement_;
};

template <typename scalar_t>
struct NanToNumFunctor {
  scalar_t operator()(scalar_t a) const {
    return _nan_to_num_replace(
        a, nan_replacement_, pos_inf_replacement_, neg_inf_replacement_);
  }
  NanToNumFunctor(
      scalar_t nan_replacement,
      scalar_t pos_inf_replacement,
      scalar_t neg_inf_replacement)
      : nan_replacement_(nan_replacement),
        pos_inf_replacement_(pos_inf_replacement),
        neg_inf_replacement_(neg_inf_replacement) {}

 private:
  scalar_t nan_replacement_;
  scalar_t pos_inf_replacement_;
  scalar_t neg_inf_replacement_;
};

Tensor nan_to_num_xpu(
    const Tensor& self,
    std::optional<double> nan,
    std::optional<double> posinf,
    std::optional<double> neginf) {
  const auto n = self.numel();
  if (nan || posinf || neginf || self.scalar_type() != kHalf ||
      !self.is_non_overlapping_and_dense() || self.is_neg() || n == 0 ||
      n > std::numeric_limits<int32_t>::max()) {
    return at::native::nan_to_num(self, nan, posinf, neginf);
  }

  // Fresh output with identical dense strides. The same linear offset
  // addresses corresponding elements even for a dense permutation.
  const c10::DeviceGuard guard(self.device());
  Tensor result(at::detail::empty_strided_xpu(
      self.sizes(), self.strides(), kHalf, self.device()));
  at::detail::Array<char*, 2> data;
  data[0] = static_cast<char*>(result.data_ptr());
  data[1] = static_cast<char*>(self.data_ptr());
  NanToNumFunctor<Half> f(
      Half(0.f),
      std::numeric_limits<Half>::max(),
      std::numeric_limits<Half>::lowest());
  const auto width = memory::can_vectorize_up_to<decltype(f)>(data);
  launch_vectorized_kernel(n, f, data, TrivialOffsetCalculator<1>{}, width);
  return result;
}

void nan_to_num_kernel(
    TensorIteratorBase& iter,
    std::optional<double> nan,
    std::optional<double> pos_inf,
    std::optional<double> neg_inf) {
  if (isComplexType(iter.dtype())) {
    AT_DISPATCH_COMPLEX_TYPES(iter.dtype(), "nan_to_num_xpu", [&]() {
      using value_t = scalar_t::value_type;
      value_t nan_replacement = static_cast<value_t>(nan.value_or(0.));
      value_t pos_inf_replacement = pos_inf.has_value()
          ? static_cast<value_t>(pos_inf.value())
          : std::numeric_limits<value_t>::max();
      value_t neg_inf_replacement = neg_inf.has_value()
          ? static_cast<value_t>(neg_inf.value())
          : std::numeric_limits<value_t>::lowest();
      gpu_kernel(
          iter,
          NanToNumComplexFunctor<scalar_t, value_t>(
              nan_replacement, pos_inf_replacement, neg_inf_replacement));
    });
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        kHalf, kBFloat16, iter.dtype(), "nan_to_num_xpu", [&]() {
          scalar_t nan_replacement = static_cast<scalar_t>(nan.value_or(0.));
          scalar_t pos_inf_replacement = pos_inf.has_value()
              ? static_cast<scalar_t>(pos_inf.value())
              : std::numeric_limits<scalar_t>::max();
          scalar_t neg_inf_replacement = neg_inf.has_value()
              ? static_cast<scalar_t>(neg_inf.value())
              : std::numeric_limits<scalar_t>::lowest();
          gpu_kernel(
              iter,
              NanToNumFunctor<scalar_t>(
                  nan_replacement, pos_inf_replacement, neg_inf_replacement));
        });
  }
}

template <typename scalar_t>
struct Expm1Functor {
  scalar_t operator()(scalar_t a) const {
    using opmath_t = at::opmath_type<scalar_t>;
    return sycl::expm1(static_cast<opmath_t>(a));
  }
};

template <typename T>
struct Expm1Functor<c10::complex<T>> {
  c10::complex<T> operator()(c10::complex<T> x) const {
    auto a = std::sin(T(.5) * x.imag());
    auto re = sycl::expm1(x.real()) * std::cos(x.imag()) - T(2) * a * a;
    auto im = std::exp(x.real()) * std::sin(x.imag());
    return c10::complex<T>(re, im);
  }
};

void expm1_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      iter.common_dtype(),
      "expm1_xpu",
      [&]() { gpu_kernel(iter, Expm1Functor<scalar_t>()); });
}

template <typename scalar_t>
struct FrexpFunctor {
  std::tuple<scalar_t, int32_t> operator()(scalar_t a) const {
    using opmath_t = at::opmath_type<scalar_t>;
    int32_t exponent;
    opmath_t x = static_cast<opmath_t>(a);
    // IGC's frexp returns +0.0 for -0.0, see
    // https://github.com/intel/intel-graphics-compiler/issues/507
    opmath_t mantissa = sycl::copysign(sycl::frexp(x, &exponent), x);
    return {static_cast<scalar_t>(mantissa), exponent};
  }
};

void frexp_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      kHalf,
      kBFloat16,
      // The iter.dtype() here is the dtype of mantissa output.
      // It's a floating point type and must be the same as the input's dtype.
      iter.dtype(),
      "frexp_xpu",
      [&]() { gpu_kernel_multiple_outputs(iter, FrexpFunctor<scalar_t>()); });
}

} // namespace at::native::xpu
