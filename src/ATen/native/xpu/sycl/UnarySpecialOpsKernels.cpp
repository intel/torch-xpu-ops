/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#include <ATen/AccumulateType.h>
#include <ATen/Dispatch.h>
#include <ATen/Dispatch_v2.h>
#include <ATen/NumericUtils.h>
#include <ATen/OpMathType.h>
#include <ATen/core/Tensor.h>
#include <ATen/native/Math.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/xpu/sycl/Loops.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/Scalar.h>
#include <c10/core/ScalarType.h>
#include <c10/util/complex.h>
#include <algorithm>
#include <numbers>

#define SYCL_EXT_ONEAPI_COMPLEX
#include <sycl/ext/oneapi/experimental/complex/complex.hpp>

#include <ATen/native/xpu/sycl/UnarySpecialOpsKernels.h>

namespace at::native::xpu {

template <typename scalar_t>
struct SigmoidFunctor {
  scalar_t operator()(scalar_t a) const {
    using opmath_t = at::opmath_type<scalar_t>;
    [[maybe_unused]] const auto one = opmath_t{1.0};
    const auto a_ = static_cast<opmath_t>(a);
    if constexpr (c10::is_complex<opmath_t>::value) {
      using value_t = typename opmath_t::value_type;
      static_assert(
          std::is_same_v<value_t, float> || std::is_same_v<value_t, double>,
          "Complex sigmoid requires float or double opmath type");
      // std::complex::exp on Windows/MSVC returns 0 instead of nan for
      // exp(finite + inf*i) if the real part exceeds some threshold;
      // the SYCL complex extension avoids this.
      namespace syclex = sycl::ext::oneapi::experimental;
      const syclex::complex<value_t> z(a_.real(), a_.imag());
      const auto e = syclex::exp(-z);
      return one / (one + opmath_t(e.real(), e.imag()));
    } else {
      return one / (one + sycl::exp(-a_));
    }
  }
};

template <typename scalar_t, int width>
struct DensePackedSigmoidKernel {
  using element_t = std::conditional_t<
      std::is_same_v<scalar_t, at::Half>,
      sycl::half,
      sycl::ext::oneapi::bfloat16>;
  using pack_t = sycl::vec<element_t, width>;

  DensePackedSigmoidKernel(const pack_t* input, pack_t* output)
      : input_(input), output_(output) {}

  // A fixed group size lets the compiler compute the global ID without
  // loading the local size from the kernel arguments.
  [[sycl::reqd_work_group_size(64)]] SYCL_REQD_SUB_GROUP_SIZE(32) void
  operator()(sycl::nd_item<1> item) const {
    const uint32_t i = item.get_global_linear_id();
    const sycl::vec<float, width> one(1.0f);
    const auto y =
        one / (one + sycl::exp(-input_[i].template convert<float>()));
    output_[i] = y.template convert<element_t, sycl::rounding_mode::rte>();
  }

 private:
  const pack_t* input_;
  pack_t* output_;
};

// The unqualified launch_vectorized_kernel call in gpu_kernel_impl_nocast
// relies on argument-dependent lookup (ADL) to select this overload for
// contiguous sigmoid inputs that require no dtype conversion.
template <typename scalar_t>
  requires(
      std::is_same_v<scalar_t, at::Half> ||
      std::is_same_v<scalar_t, at::BFloat16>)
static inline void launch_vectorized_kernel(
    int64_t n,
    const SigmoidFunctor<scalar_t>& f,
    at::detail::Array<char*, 2> data,
    TrivialOffsetCalculator<1> input_calc,
    int vec_size) {
  constexpr int group = 64;
  constexpr int subgroup = 32;
  const int64_t wave = at::xpu::getDeviceMaxWorkItems();
  // The 2.75-wave cutoff is empirical. Width 2 exposes more parallelism
  // on small inputs, while width 4 works better on larger inputs.
  const int width = n <= 11 * wave / 4 ? 2 : 4;
  const auto* device = at::xpu::getCurrentDeviceProperties();
  const auto& sizes = device->sub_group_sizes;
  if (vec_size < width || n % (group * width) != 0 ||
      device->max_work_group_size < group ||
      std::find(sizes.begin(), sizes.end(), subgroup) == sizes.end()) {
    return launch_vectorized_kernel<SigmoidFunctor<scalar_t>>(
        n, f, data, input_calc, vec_size);
  }

  auto launch = [&]<int W>() {
    using kernel_t = DensePackedSigmoidKernel<scalar_t, W>;
    using pack_t = typename kernel_t::pack_t;
    sycl_kernel_submit(
        n / W,
        group,
        getCurrentXPUStream(),
        kernel_t{
            reinterpret_cast<const pack_t*>(data[1]),
            reinterpret_cast<pack_t*>(data[0])});
  };
  if (width == 2) {
    launch.template operator()<2>();
  } else {
    launch.template operator()<4>();
  }
}

void sigmoid_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_V2(
      iter.common_dtype(),
      "sigmoid_xpu",
      AT_WRAP([&]() { gpu_kernel(iter, SigmoidFunctor<scalar_t>()); }),
      AT_EXPAND(AT_FLOATING_TYPES),
      AT_EXPAND(AT_COMPLEX_TYPES),
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      kComplexHalf,
      kBComplex32);
}

template <typename scalar_t>
struct ErfFunctor {
  scalar_t operator()(scalar_t a) const {
    return sycl::erf(float(a));
  }
};

template <>
struct ErfFunctor<double> {
  double operator()(double a) const {
    return sycl::erf(a);
  }
};

template <typename scalar_t>
struct ErfcFunctor {
  scalar_t operator()(scalar_t a) const {
    return sycl::erfc(float(a));
  }
};

template <>
struct ErfcFunctor<double> {
  double operator()(double a) const {
    return sycl::erfc(a);
  }
};

void erf_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      ScalarType::Half,
      ScalarType::BFloat16,
      iter.common_dtype(),
      "erf_xpu",
      [&]() { gpu_kernel(iter, ErfFunctor<scalar_t>()); });
}

void erfc_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      ScalarType::Half,
      ScalarType::BFloat16,
      iter.common_dtype(),
      "erfc_xpu",
      [&]() { gpu_kernel(iter, ErfcFunctor<scalar_t>()); });
}

template <typename scalar_t>
struct ErfinvFunctor {
  scalar_t operator()(scalar_t in) const {
    using opmath_t = at::opmath_type<scalar_t>;
    return calc_erfinv(static_cast<opmath_t>(in));
  }
};

void erfinv_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      ScalarType::Half,
      ScalarType::BFloat16,
      iter.common_dtype(),
      "erfinv_xpu",
      [&]() { gpu_kernel(iter, ErfinvFunctor<scalar_t>()); });
}

template <typename scalar_t>
struct Exp2Functor {
  scalar_t operator()(scalar_t a) const {
    using opmath_t = at::opmath_type<scalar_t>;
    return sycl::exp2(static_cast<opmath_t>(a));
  }
};

template <typename T>
struct Exp2Functor<c10::complex<T>> {
  c10::complex<T> operator()(c10::complex<T> x) const {
    // There is no std::exp2 overload for complex, so instead
    // use the identity 2^x = e^(ln(2) * x)
    return std::exp(std::numbers::ln2_v<T> * x);
  }
};

void exp2_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      iter.common_dtype(),
      "exp2_xpu",
      [&]() { gpu_kernel(iter, Exp2Functor<scalar_t>()); });
}

template <typename scalar_t>
struct Logit0Functor {
  using T_ACC = acc_type_device<scalar_t, c10::DeviceType::XPU>;
  scalar_t operator()(scalar_t x) const {
    const T_ACC x_acc = static_cast<T_ACC>(x);
    // suppress compiler optimization on data type promotion.
    volatile T_ACC res = sycl::log(x_acc / (T_ACC(1) - x_acc));
    return res;
  }
};

template <typename scalar_t>
struct Logit1Functor {
  using T_ACC = acc_type_device<scalar_t, c10::DeviceType::XPU>;
  scalar_t operator()(scalar_t x) const {
    const T_ACC x_acc = static_cast<T_ACC>(x);
    T_ACC z = x_acc < lo_ ? lo_ : (x_acc > hi_ ? hi_ : x_acc);
    // suppress compiler optimization on data type promotion.
    volatile T_ACC res = sycl::log(z / (T_ACC(1) - z));
    return res;
  }
  Logit1Functor(const T_ACC lo, const T_ACC hi) : lo_(lo), hi_(hi) {}

 private:
  T_ACC lo_;
  T_ACC hi_;
};

void logit_kernel(TensorIteratorBase& iter, const Scalar& eps_scalar) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      iter.common_dtype(),
      "logit_xpu",
      [&]() {
        using T_ACC = acc_type_device<scalar_t, c10::DeviceType::XPU>;
        const T_ACC eps = eps_scalar.to<T_ACC>();
        if (eps < T_ACC(0)) {
          gpu_kernel(iter, Logit0Functor<scalar_t>());
        } else {
          const T_ACC lo = eps;
          const T_ACC hi = T_ACC(1) - eps;
          gpu_kernel(iter, Logit1Functor<scalar_t>(lo, hi));
        }
      });
}

template <typename scalar_t>
struct I0Functor {
  scalar_t operator()(scalar_t a) const {
    using opmath_t = at::opmath_type<scalar_t>;
    return calc_i0<opmath_t>(a);
  }
};

void i0_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      ScalarType::Half,
      ScalarType::BFloat16,
      iter.common_dtype(),
      "i0_xpu",
      [&]() { gpu_kernel(iter, I0Functor<scalar_t>()); });
}

template <typename scalar_t>
struct I0eFunctor {
  scalar_t operator()(scalar_t a) const {
    using opmath_t = at::opmath_type<scalar_t>;
    return calc_i0e<opmath_t>(a);
  }
};

void i0e_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      ScalarType::Half,
      ScalarType::BFloat16,
      iter.common_dtype(),
      "i0e_xpu",
      [&]() { gpu_kernel(iter, I0eFunctor<scalar_t>()); });
}

template <typename scalar_t>
struct I1Functor {
  scalar_t operator()(scalar_t a) const {
    using opmath_t = at::opmath_type<scalar_t>;
    return calc_i1<opmath_t>(a);
  }
};

void i1_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      ScalarType::Half,
      ScalarType::BFloat16,
      iter.common_dtype(),
      "i1_xpu",
      [&]() { gpu_kernel(iter, I1Functor<scalar_t>()); });
}

template <typename scalar_t>
struct I1eFunctor {
  scalar_t operator()(scalar_t a) const {
    using opmath_t = at::opmath_type<scalar_t>;
    return calc_i1e<opmath_t>(a);
  }
};

void i1e_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      ScalarType::Half,
      ScalarType::BFloat16,
      iter.common_dtype(),
      "i1e_xpu",
      [&]() { gpu_kernel(iter, I1eFunctor<scalar_t>()); });
}

template <typename scalar_t>
struct NdtriFunctor {
  scalar_t operator()(scalar_t a) const {
    return calc_ndtri(a);
  }
};

void ndtri_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_TYPES(iter.common_dtype(), "ndtri_xpu", [&]() {
    gpu_kernel(iter, NdtriFunctor<scalar_t>());
  });
}

template <typename scalar_t>
struct LogNdtrFunctor {
  scalar_t operator()(scalar_t a) const {
    return calc_log_ndtr(a);
  }
};

void log_ndtr_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_TYPES(iter.common_dtype(), "log_ndtr_xpu", [&]() {
    gpu_kernel(iter, LogNdtrFunctor<scalar_t>());
  });
}

template <typename scalar_t>
struct EntrFunctor {
  scalar_t operator()(scalar_t x) const {
    if (at::_isnan(x)) {
      return x;
    } else if (x > 0) {
      using opmath_t = at::opmath_type<scalar_t>;
      return static_cast<scalar_t>(
          static_cast<opmath_t>(-x) * sycl::log(static_cast<opmath_t>(x)));
    } else if (x == 0) {
      return 0;
    }
    return static_cast<scalar_t>(-std::numeric_limits<scalar_t>::infinity());
  }
};

void entr_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      ScalarType::Half,
      ScalarType::BFloat16,
      iter.common_dtype(),
      "entr_xpu",
      [&]() { gpu_kernel(iter, EntrFunctor<scalar_t>()); });
}

template <typename scalar_t>
struct ErfcxFunctor {
  scalar_t operator()(scalar_t a) const {
    return calc_erfcx(a);
  }
};

void erfcx_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_TYPES(iter.common_dtype(), "erfcx_xpu", [&]() {
    gpu_kernel(iter, ErfcxFunctor<scalar_t>());
  });
}

template <typename scalar_t>
struct SincFunctor {
  scalar_t operator()(scalar_t a) const {
    if (a == scalar_t(0)) {
      return scalar_t(1);
    } else {
      using opmath_t = at::opmath_type<scalar_t>;
      opmath_t product = c10::detail::pi<opmath_t>() * opmath_t{a};
      if constexpr (c10::is_complex<opmath_t>::value) {
        return static_cast<scalar_t>(std::sin(product) / product);
      } else {
        return static_cast<scalar_t>(sycl::sin(product) / product);
      }
    }
  }
};

void sinc_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2(
      ScalarType::Half,
      ScalarType::BFloat16,
      iter.common_dtype(),
      "sinc_xpu",
      [&]() { gpu_kernel(iter, SincFunctor<scalar_t>()); });
}

template <typename scalar_t>
struct KaiserWindowFunctor {
  using opmath_t = at::opmath_type<scalar_t>;

  scalar_t operator()(scalar_t a) const {
    opmath_t norm = static_cast<opmath_t>(a) * inv_alpha_ - 1;
    opmath_t sqrt_term = std::max<opmath_t>(0, 1 - norm * norm);
    return calc_i0(beta_ * sycl::sqrt(sqrt_term)) * inv_i0_beta_;
  }

  KaiserWindowFunctor(opmath_t beta, opmath_t inv_alpha, opmath_t inv_i0_beta)
      : beta_(beta), inv_alpha_(inv_alpha), inv_i0_beta_(inv_i0_beta) {}

 private:
  opmath_t beta_;
  opmath_t inv_alpha_;
  opmath_t inv_i0_beta_;
};

void kaiser_window_kernel(
    TensorIteratorBase& iter,
    int64_t window_length,
    double beta) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      ScalarType::Half,
      ScalarType::BFloat16,
      iter.common_dtype(),
      "kaiser_window_xpu",
      [&]() {
        using opmath_t = at::opmath_type<scalar_t>;
        const opmath_t inv_alpha =
            static_cast<opmath_t>(2.0 / (window_length - 1));
        const opmath_t beta_opmath = static_cast<opmath_t>(beta);
        const opmath_t inv_i0_beta = 1.0 / calc_i0(beta_opmath);
        gpu_kernel(
            iter,
            KaiserWindowFunctor<scalar_t>(beta_opmath, inv_alpha, inv_i0_beta));
      });
}

} // namespace at::native::xpu
