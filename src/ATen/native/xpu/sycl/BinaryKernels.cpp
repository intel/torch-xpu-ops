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
#include <ATen/ExpandUtils.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/ops/mul_native.h>
#include <ATen/ops/rsub_native.h>
#include <ATen/xpu/EmptyTensor.h>
#include <torch/library.h>

#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include <ATen/native/xpu/sycl/BinaryInternal.h>
#include <ATen/native/xpu/sycl/Loops.h>

#include <ATen/native/xpu/sycl/BinaryKernels.h>

namespace at::native::xpu {

template <typename opmath_t>
struct AddFunctor {
  opmath_t operator()(opmath_t a, opmath_t b) const {
    return a + alpha_ * b;
  }
  AddFunctor(opmath_t alpha) : alpha_(alpha) {}

 private:
  opmath_t alpha_;
};

void add_kernel(TensorIteratorBase& iter, const c10::Scalar& alpha) {
  auto common_dtype = iter.common_dtype();
  if (common_dtype == kComplexHalf) {
    using scalar_t = c10::complex<c10::Half>;
    using opmath_t = opmath_type<scalar_t>;
    opmath_gpu_kernel_with_scalars<scalar_t>(
        iter, AddFunctor(alpha.to<opmath_t>()));
  } else {
    AT_DISPATCH_V2(
        iter.common_dtype(),
        "add_xpu",
        AT_WRAP([&]() {
          using opmath_t = opmath_type<scalar_t>;
          opmath_gpu_kernel_with_scalars<scalar_t>(
              iter, AddFunctor(alpha.to<opmath_t>()));
        }),
        AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX),
        kHalf,
        kBFloat16,
        kBool,
        kBComplex32);
  }
}

void sub_kernel(TensorIteratorBase& iter, const c10::Scalar& alpha) {
  add_kernel(iter, -alpha);
}

void mul_kernel(TensorIteratorBase& iter) {
  auto common_dtype = iter.common_dtype();
  if (common_dtype == kComplexHalf) {
    using scalar_t = c10::complex<c10::Half>;
    using opmath_t = opmath_type<scalar_t>;
    opmath_symmetric_gpu_kernel_with_scalars<scalar_t>(
        iter, MulFunctor<opmath_t>());
  } else {
    AT_DISPATCH_V2(
        iter.common_dtype(),
        "mul_xpu",
        AT_WRAP([&]() {
          using opmath_t = opmath_type<scalar_t>;
          opmath_symmetric_gpu_kernel_with_scalars<scalar_t>(
              iter, MulFunctor<opmath_t>());
        }),
        AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX),
        kHalf,
        kBFloat16,
        kBool,
        kBComplex32);
  }
}

namespace {

// A full tile uses 128 work-items for 16-bit values and 256 for float.
constexpr int kScalarTile = 1024;
constexpr int kScalarBytes = 16;

struct ScalarRsub {
  float other;
  float scale;
  float operator()(float value) const {
    return other + scale * value;
  }
};

struct ScalarMul {
  float other;
  float operator()(float value) const {
    return other * value;
  }
};

template <typename T, typename F>
struct TiledScalarOp {
  F op;
  T operator()(T x) const {
    return T(op(static_cast<float>(x)));
  }
};

template <typename T, typename F>
void launch_dense_scalar(const Tensor& out, const Tensor& self, F op) {
  constexpr int width = kScalarBytes / sizeof(T);
  at::detail::Array<char*, 2> data;
  data[0] = static_cast<char*>(out.data_ptr());
  data[1] = static_cast<char*>(self.data_ptr());
  using Kernel = VectorizedElementwiseKernel<
      width,
      TiledScalarOp<T, F>,
      decltype(data),
      TrivialOffsetCalculator<1>,
      true,
      kScalarTile / width>;
  const auto n = self.numel();
  auto& queue = getCurrentXPUStream().queue();
  const sycl::nd_range<1> range(size_t(n / width), kScalarTile / width);
  const Kernel kernel(n, {op}, data, {});
  // Follow SYCLHelpers.h on pre-Xe2 devices. The copy engine can otherwise
  // read stale data after an eventless submission.
  if (getCurrentDeviceProperties()->architecture <
      syclexp::architecture::intel_gpu_bmg_g21) {
    queue.parallel_for(range, kernel);
  } else {
    syclexp::nd_launch(queue, range, kernel);
  }
}

bool scalar_supported(const Scalar& value) {
  return !value.isSymbolic() &&
      (value.isIntegral(false) || value.isFloatingPoint()) &&
      std::abs(value.toDouble()) <= std::numeric_limits<float>::max();
}

template <typename F>
Tensor try_dense_scalar(const Tensor& self, F op) {
  const auto type = self.scalar_type();
  constexpr bool allow_float = std::is_same_v<F, ScalarMul>;
  if (type != kHalf && type != kBFloat16 && !(allow_float && type == kFloat)) {
    return {};
  }
  const auto n = self.numel();
  if (n == 0 || n > INT32_MAX || !self.is_non_overlapping_and_dense() ||
      self.is_neg() || self._is_zerotensor() || n % kScalarTile != 0 ||
      reinterpret_cast<uintptr_t>(self.data_ptr()) % kScalarBytes != 0) {
    return {};
  }

  const c10::DeviceGuard guard(self.device());
  // Preserve the physical order of dense permutations. Singleton dimensions
  // can have arbitrary strides, so infer the same output layout as
  // TensorIterator.
  Tensor out(at::detail::empty_strided_xpu(
      self.sizes(),
      at::infer_dense_strides(self.sizes(), self.strides()),
      type,
      self.device()));
  if (reinterpret_cast<uintptr_t>(out.data_ptr()) % kScalarBytes != 0) {
    return {};
  }
  if (type == kHalf) {
    launch_dense_scalar<Half>(out, self, op);
  } else if (type == kBFloat16) {
    launch_dense_scalar<BFloat16>(out, self, op);
  } else if constexpr (allow_float) {
    launch_dense_scalar<float>(out, self, op);
  }
  return out;
}

Tensor rsub_scalar_xpu(
    const Tensor& self,
    const Scalar& other,
    const Scalar& alpha) {
  if (scalar_supported(other) && scalar_supported(alpha)) {
    // Match the add kernel used by sub with the operands reversed.
    auto out =
        try_dense_scalar(self, ScalarRsub{other.toFloat(), (-alpha).toFloat()});
    if (out.defined()) {
      return out;
    }
  }
  return at::native::rsub(self, other, alpha);
}

Tensor mul_scalar_xpu(const Tensor& self, const Scalar& other) {
  if (scalar_supported(other)) {
    auto out = try_dense_scalar(self, ScalarMul{other.toFloat()});
    if (out.defined()) {
      return out;
    }
  }
  return at::native::mul(self, other);
}

TORCH_LIBRARY_IMPL(aten, XPU, m) {
  m.impl("rsub.Scalar", TORCH_FN(rsub_scalar_xpu));
  m.impl("mul.Scalar", TORCH_FN(mul_scalar_xpu));
}

} // namespace
} // namespace at::native::xpu
