/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Portions of this file are derived from PyTorch
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once

#include <ATen/NumericUtils.h>
#include <ATen/OpMathType.h>
#include <ATen/detail/FunctionTraits.h>
#include <ATen/native/cpu/zmath.h>
#include <c10/macros/Macros.h>
#include <comm/XPUPair.h>
#include <sycl/sycl.hpp>
#include <cmath>
#include <complex>
#include <type_traits>

namespace at {
namespace native {
namespace xpu {

template <typename scalar_t, typename index_t>
struct WelfordData {
  scalar_t mean;
  scalar_t m2;
  index_t n;
  scalar_t nf;

  WelfordData() : mean(0), m2(0), n(0), nf(0) {}

  WelfordData(scalar_t mean, scalar_t m2, index_t n, scalar_t nf)
      : mean(mean), m2(m2), n(n), nf(nf) {}
};

template <
    typename scalar_t,
    typename acc_scalar_t,
    typename index_t,
    typename res_t>
struct WelfordOps {
  acc_scalar_t correction;
  bool take_sqrt;

 public:
  using acc_t = WelfordData<acc_scalar_t, index_t>;
  inline acc_t reduce(acc_t acc, scalar_t data, index_t /*idx*/) const {
    // We accumulate n in index_t to avoid cumulative rounding error, but still
    // need nf for use in combine where int32 may overflow.
    index_t new_n = acc.n + 1;
    acc_scalar_t new_nf = static_cast<acc_scalar_t>(new_n);
    acc_scalar_t delta = data - acc.mean;
    acc_scalar_t new_mean = acc.mean + delta / new_nf;
    acc_scalar_t new_delta = data - new_mean;
    return {
        new_mean,
        acc.m2 + delta * new_delta,
        new_n,
        new_nf,
    };
  }
  inline acc_t combine(acc_t a, acc_t b) const {
    if (a.nf == 0) {
      return b;
    }
    if (b.nf == 0) {
      return a;
    }
    acc_scalar_t delta = b.mean - a.mean;
    acc_scalar_t new_count = a.nf + b.nf;
    acc_scalar_t nb_over_n = b.nf / new_count;
    return {
        a.mean + delta * nb_over_n,
        a.m2 + b.m2 + delta * delta * a.nf * nb_over_n,
        // setting acc.n as -1 since acc.n might not be able to represent the
        // count correctly within its range, setting it to -1 to avoid confusion
        -1,
        new_count};
  }
  inline res_t project(acc_t acc) const {
    const auto mean = static_cast<scalar_t>(acc.mean);
    const auto divisor = acc.nf > correction ? acc.nf - correction : 0;
    const auto var = acc.m2 / divisor;
    res_t results(take_sqrt ? sycl::sqrt(var) : var, mean);
    return results;
  }

  static C10_DEVICE acc_t translate_idx(acc_t acc, int64_t /*base_idx*/) {
    return acc;
  }

  WelfordOps(acc_scalar_t correction, bool take_sqrt)
      : correction(correction), take_sqrt(take_sqrt) {}
};

template <
    typename scalar_t,
    typename acc_t = scalar_t,
    typename factor_t = acc_t,
    typename out_t = acc_t>
struct MeanOps {
  factor_t factor;

  inline acc_t reduce(acc_t a, scalar_t b, int64_t /*idx*/) const {
    return combine(a, static_cast<acc_t>(b));
  }

  inline acc_t combine(acc_t a, acc_t b) const {
    return a + b;
  }

  inline out_t project(acc_t a) const {
    return a * factor;
  }

  static acc_t translate_idx(acc_t acc, int64_t /*base_idx*/) {
    return acc;
  }

  MeanOps(factor_t factor) : factor(factor) {}
};

// This accumulator template is used to calculate the minimum absolute value of
// a set of numbers.
// `scalar_t` is the type of the input and `acc_t` is the type of the
// accumulated value. These types differ for complex number input support.
template <typename scalar_t, typename acc_t = scalar_t, typename out_t = acc_t>
struct AbsMinOps {
  inline acc_t reduce(acc_t acc, scalar_t data, int64_t /*idx*/) const {
    return min_impl(
        acc, static_cast<acc_t>(std::abs(at::opmath_type<scalar_t>(data))));
  }

  inline acc_t combine(acc_t a, acc_t b) const {
    return min_impl(a, b);
  }

  inline out_t project(acc_t a) const {
    return a;
  }

  static acc_t translate_idx(acc_t acc, int64_t /*base_idx*/) {
    return acc;
  }
};

// This accumulator template is used to calculate the maximum absolute value of
// a set of numbers.
// `scalar_t` is the type of the input and `acc_t` is the type of the
// accumulated value. These types differ for complex number input support.
template <typename scalar_t, typename acc_t = scalar_t, typename out_t = acc_t>
struct AbsMaxOps {
  inline acc_t reduce(acc_t acc, scalar_t data, int64_t /*idx*/) const {
    return max_impl(
        acc, static_cast<acc_t>(std::abs(at::opmath_type<scalar_t>(data))));
  }

  inline acc_t combine(acc_t a, acc_t b) const {
    return max_impl(a, b);
  }

  inline out_t project(acc_t a) const {
    return a;
  }

  static acc_t translate_idx(acc_t acc, int64_t /*base_idx*/) {
    return acc;
  }
};

// This accumulator template is used to calculate the norm of the absolute value
// of a set of numbers.
// `scalar_t` is the type of the input and `acc_t` is the type of the
// accumulated value. These types differ for complex number input support.
// `apply_root` controls whether to apply the final root: if true, returns
// (sum(|x|^p))^(1/p); if false, returns sum(|x|^p) (used by linalg._powsum).
template <
    typename scalar_t,
    typename acc_t = scalar_t,
    typename out_t = acc_t,
    bool apply_root = true>
struct NormOps {
  acc_t norm_;

  inline acc_t reduce(acc_t acc, scalar_t data, int64_t /*idx*/) const {
    return acc +
        sycl::pow(
               static_cast<acc_t>(std::abs(at::opmath_type<scalar_t>(data))),
               norm_);
  }

  inline acc_t combine(acc_t a, acc_t b) const {
    return a + b;
  }

  inline out_t project(acc_t a) const {
    if constexpr (apply_root) {
      return sycl::pow(a, static_cast<acc_t>(1.0) / norm_);
    } else {
      return a;
    }
  }

  static acc_t translate_idx(acc_t acc, int64_t /*base_idx*/) {
    return acc;
  }

  NormOps(acc_t norm_) : norm_(norm_) {}
};

// This accumulator template is used to calculate the order zero norm of the
// absolute value of a set of numbers.
// `scalar_t` is the type of the input and `acc_t` is the type of the
// accumulated value. These types differ for complex number input support.
template <typename scalar_t, typename acc_t = scalar_t, typename out_t = acc_t>
struct NormZeroOps {
  inline acc_t reduce(acc_t acc, scalar_t data, int64_t /*idx*/) const {
    return acc +
        (data == static_cast<scalar_t>(0) ? static_cast<acc_t>(0)
                                          : static_cast<acc_t>(1));
  }

  inline acc_t combine(acc_t a, acc_t b) const {
    return a + b;
  }

  inline out_t project(acc_t a) const {
    return a;
  }

  static acc_t translate_idx(acc_t acc, int64_t /*base_idx*/) {
    return acc;
  }
};

// This accumulator template is used to calculate the order one norm of the
// absolute value of a set of numbers.
// `scalar_t` is the type of the input and `acc_t` is the type of the
// accumulated value. These types differ for complex number input support.
template <typename scalar_t, typename acc_t = scalar_t, typename out_t = acc_t>
struct NormOneOps {
  inline acc_t reduce(acc_t acc, scalar_t data, int64_t /*idx*/) const {
    return acc + static_cast<acc_t>(std::abs(at::opmath_type<scalar_t>(data)));
  }

  inline acc_t combine(acc_t a, acc_t b) const {
    return a + b;
  }

  inline out_t project(acc_t a) const {
    return a;
  }

  static acc_t translate_idx(acc_t acc, int64_t /*base_idx*/) {
    return acc;
  }
};

template <typename acc_t>
struct AbsSwitch {};

template <typename scalar_t, typename acc_t>
inline acc_t abs_if_complex(scalar_t data, AbsSwitch<acc_t>) {
  return static_cast<acc_t>(data);
}

template <typename scalar_t, typename acc_t>
inline acc_t abs_if_complex(std::complex<scalar_t> data, AbsSwitch<acc_t>) {
  return static_cast<acc_t>(std::abs(data));
}

template <typename scalar_t, typename acc_t>
inline acc_t abs_if_complex(c10::complex<scalar_t> data, AbsSwitch<acc_t>) {
  return static_cast<acc_t>(
      std::abs(at::opmath_type<c10::complex<scalar_t>>(data)));
}

// This accumulator template is used to calculate the order two norm of the
// absolute value of a set of numbers.
// `scalar_t` is the type of the input and `acc_t` is the type of the
// accumulated value. These types differ for complex number input support.
// `apply_root` controls whether to apply the final sqrt: if true, returns
// sqrt(sum(|x|^2)); if false, returns sum(|x|^2) (used by linalg._powsum).
template <
    typename scalar_t,
    typename acc_t = scalar_t,
    typename out_t = acc_t,
    bool apply_root = true>
struct NormTwoOps {
  inline acc_t reduce(acc_t acc, scalar_t data, int64_t /*idx*/) const {
    acc_t data_ = abs_if_complex(data, AbsSwitch<acc_t>());
    return acc + data_ * data_;
  }

  inline acc_t combine(acc_t a, acc_t b) const {
    return a + b;
  }

  inline out_t project(acc_t a) const {
    if constexpr (apply_root) {
      return sycl::sqrt(a);
    } else {
      return a;
    }
  }

  static acc_t translate_idx(acc_t acc, int64_t /*base_idx*/) {
    return acc;
  }
};

template <typename acc_t, typename data_t>
struct NanSumOps {
  inline acc_t reduce(acc_t a, data_t b, int64_t /*idx*/) const {
    return a + (at::_isnan(b) ? acc_t{0.} : acc_t{b});
  }

  inline acc_t combine(acc_t a, acc_t b) const {
    return a + b;
  }

  inline data_t project(acc_t a) const {
    return data_t{a};
  }

  static acc_t translate_idx(acc_t acc, int64_t /*base_idx*/) {
    return acc;
  }
};

namespace detail {

template <typename scalar_t>
struct LessOrNan {
  bool operator()(scalar_t a, scalar_t b, int64_t idx_a, int64_t idx_b) const {
    // If (a == b), then choose the one with lower idx, else min(a, b)
    if (at::_isnan(a)) {
      if (at::_isnan(b)) {
        return idx_a < idx_b;
      }
      return true;
    }
    return (a == b) ? idx_a < idx_b : (a < b);
  }
};

template <typename scalar_t>
struct GreaterOrNan {
  bool operator()(scalar_t a, scalar_t b, int64_t idx_a, int64_t idx_b) const {
    // If (a == b), then choose the one with lower idx, else max(a, b)
    if (at::_isnan(a)) {
      if (at::_isnan(b)) {
        return idx_a < idx_b;
      }
      return true;
    }
    return (a == b) ? idx_a < idx_b : (a > b);
  }
};

// Like LessOrNan / GreaterOrNan, but ties (including two NaNs) keep b without
// comparing indices. Only valid when b's index is smaller than a's.
template <typename scalar_t>
struct LessOrNanNoIdx {
  bool operator()(scalar_t a, scalar_t b) const {
    return at::_isnan(a) ? !at::_isnan(b) : (a < b);
  }
};

template <typename scalar_t>
struct GreaterOrNanNoIdx {
  bool operator()(scalar_t a, scalar_t b) const {
    return at::_isnan(a) ? !at::_isnan(b) : (a > b);
  }
};

template <typename comp_t, typename reduce_comp_t>
struct MinMaxReductionOps {
  using scalar_t = typename binary_function_traits<comp_t>::arg1_t;
  using index_t = int64_t;
  using arg_t = at::xpu::pair<scalar_t, index_t>;

  static arg_t project(arg_t arg) {
    return arg;
  }

  // Reduce.h feeds each accumulator strictly increasing indices, so reduce()
  // needs no index compare and one accumulator per output suffices.
  static constexpr bool single_accumulator = true;

  static arg_t reduce(arg_t arg, scalar_t val, int64_t idx) {
    return reduce_comp_t{}(val, arg.first) ? arg_t(val, idx) : arg;
  }

  static arg_t combine(arg_t a, arg_t b) {
    return comp_t{}(a.first, b.first, a.second, b.second) ? a : b;
  }

  static arg_t translate_idx(arg_t a, int64_t base_idx) {
    return {a.first, a.second + base_idx};
  }
};

template <typename comp_t, typename reduce_comp_t>
struct ArgReductionOps : public MinMaxReductionOps<comp_t, reduce_comp_t> {
  using base_t = MinMaxReductionOps<comp_t, reduce_comp_t>;
  using typename base_t::arg_t;
  using typename base_t::index_t;
  using typename base_t::scalar_t;

  static index_t project(arg_t arg) {
    return arg.second;
  }
};

} // namespace detail

template <typename scalar_t>
struct ArgMaxOps : public detail::ArgReductionOps<
                       detail::GreaterOrNan<scalar_t>,
                       detail::GreaterOrNanNoIdx<scalar_t>> {};

template <typename scalar_t>
struct ArgMinOps : public detail::ArgReductionOps<
                       detail::LessOrNan<scalar_t>,
                       detail::LessOrNanNoIdx<scalar_t>> {};

template <typename scalar_t>
struct MinOps : public detail::MinMaxReductionOps<
                    detail::LessOrNan<scalar_t>,
                    detail::LessOrNanNoIdx<scalar_t>> {};

template <typename scalar_t>
struct MaxOps : public detail::MinMaxReductionOps<
                    detail::GreaterOrNan<scalar_t>,
                    detail::GreaterOrNanNoIdx<scalar_t>> {};

template <typename scalar_t, typename acc_scalar_t, typename index_t>
struct MinMaxOps {
  using acc_t = at::xpu::pair<acc_scalar_t, acc_scalar_t>;
  inline acc_t reduce(acc_t acc, scalar_t data, index_t /*idx*/) const {
    return combine(acc, {data, data});
  }

  inline acc_t combine(acc_t a, acc_t b) const {
    auto min_val =
        (at::_isnan(a.first) || a.first < b.first) ? a.first : b.first;
    auto max_val =
        (at::_isnan(a.second) || a.second > b.second) ? a.second : b.second;

    return {min_val, max_val};
  }

  inline acc_t project(acc_t acc) const {
    return acc;
  }

  static acc_t translate_idx(acc_t acc, int64_t /*base_idx*/) {
    return acc;
  }
};

} // namespace xpu
} // namespace native
} // namespace at

#undef MAX
#undef MIN
