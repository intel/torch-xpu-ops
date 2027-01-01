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
#include <ATen/native/TensorIterator.h>

#include <ATen/native/xpu/sycl/Loops.h>

#include <ATen/native/xpu/sycl/CompareKernels.h>

#include <functional>
#include <type_traits>

namespace at {
namespace native {
namespace xpu {

enum class EqOpType { EQ, NE };

template <typename scalar_t>
struct CompareEqFunctor {
  CompareEqFunctor(EqOpType op) : op_(op) {}
  const EqOpType op_;
  bool operator()(scalar_t a, scalar_t b) const {
    if (op_ == EqOpType::EQ) {
      return a == b;
    } else { // NE
      return a != b;
    }
  }
};

void compare_eq_ne_kernel(TensorIteratorBase& iter, EqOpType op) {
  AT_DISPATCH_V2(
      iter.common_dtype(),
      "compare_eq_ne_xpu",
      AT_WRAP([&]() {
        opmath_symmetric_gpu_kernel_with_scalars<scalar_t, bool>(
            iter, CompareEqFunctor<scalar_t>(op));
      }),
      AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX),
      kComplexHalf,
      kBComplex32,
      kHalf,
      kBFloat16,
      kBool,
      AT_EXPAND(AT_FLOAT8_TYPES),
      AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES),
      kFloat4_e2m1fn_x2);
}

void eq_kernel(TensorIteratorBase& iter) {
  compare_eq_ne_kernel(iter, EqOpType::EQ);
}

enum class OpType { GE, GT, LE, LT };

template <typename scalar_t>
struct CompareFunctor {
  constexpr CompareFunctor(OpType op) : op_(op){};
  OpType op_;
  bool operator()(scalar_t a, scalar_t b) const {
    if (op_ == OpType::GE) {
      return a >= b;
    } else if (op_ == OpType::GT) {
      return a > b;
    } else if (op_ == OpType::LE) {
      return a <= b;
    } else { // LT
      return a < b;
    }
  }
};

// Reflects the comparison operator, so reflect(op)(a, b) == op(b, a)
OpType reflect(OpType x) {
  switch (x) {
    case OpType::GE:
      return OpType::LE;
    case OpType::GT:
      return OpType::LT;
    case OpType::LE:
      return OpType::GE;
    case OpType::LT:
      return OpType::GT;
  }
  TORCH_INTERNAL_ASSERT(false, "Invalid OpType");
}

template <typename scalar_t, typename fn_t>
struct CompareScalarFunctor {
  CompareScalarFunctor(scalar_t rhs, fn_t fn) : rhs_(rhs), fn_(fn) {}
  bool operator()(scalar_t lhs) const {
    return fn_(lhs, rhs_);
  }
  scalar_t rhs_;
  fn_t fn_;
};

template <typename scalar_t>
void compare_scalar_kernel(TensorIteratorBase& iter, OpType op, scalar_t rhs) {
  CompareFunctor<scalar_t> f(op);
  auto caller = CompareScalarFunctor<scalar_t, decltype(f)>(rhs, f);
  gpu_kernel(iter, caller);
}

template <typename scalar_t>
void compare_kernel_impl(TensorIteratorBase& iter, OpType op) {
  // If either input is a cpu scalar, perform the equivalent comparison
  // where the scalar is on the right hand side. This saves us from
  // generating two otherwise identical kernels with mirrored
  // arguments.
  if (iter.is_cpu_scalar(1)) {
    const scalar_t lhs = iter.scalar_value<scalar_t>(1);
    iter.remove_operand(1);
    const DeviceGuard device_guard(iter.device(1));
    compare_scalar_kernel(iter, reflect(op), lhs);
  } else if (iter.is_cpu_scalar(2)) {
    const scalar_t rhs = iter.scalar_value<scalar_t>(2);
    iter.remove_operand(2);
    compare_scalar_kernel(iter, op, rhs);
  } else {
    CompareFunctor<scalar_t> f(op);
    gpu_kernel(iter, f);
  }
}

inline void compare_kernel_with_scalars(TensorIteratorBase& iter, OpType op) {
  AT_DISPATCH_ALL_TYPES_AND3(
      kHalf, kBFloat16, kBool, iter.common_dtype(), "compare_xpu", [&]() {
        compare_kernel_impl<scalar_t>(iter, op);
      });
}

void ge_kernel(TensorIteratorBase& iter) {
  compare_kernel_with_scalars(iter, OpType::GE);
}

void gt_kernel(TensorIteratorBase& iter) {
  compare_kernel_with_scalars(iter, OpType::GT);
}

// Keep each group within one row, including 128-column batched comparisons.
constexpr int outer_compare_vec = 4;
template <int dims>
constexpr int outer_compare_group_size = dims == 3 ? 32 : 64;

template <int dims, int rows, typename Compare>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<dims>))
void outer_compare_kernel(
    const int64_t* columns,
    const int64_t* row_values,
    bool* output,
    uint32_t width,
    uint32_t height) {
  constexpr int vec = outer_compare_vec;
  using result_t = memory::aligned_vector<bool, vec>;
  const auto item = syclext::this_work_item::get_nd_item<dims>();
  const uint32_t batch = dims == 3 ? item.get_group(0) : 0;
  const uint32_t row = batch * height + item.get_group(dims - 2) * rows;
  const uint32_t col = item.get_global_id(dims - 1) * vec;
  const auto values =
      memory::load_vector<vec>(columns + batch * width + col, 0);
#pragma unroll
  for (int r = 0; r < rows; ++r) {
    const auto value = row_values[row + r];
    result_t result;
#pragma unroll
    for (int j = 0; j < vec; ++j) {
      result.val[j] = Compare{}(values.val[j], value);
    }
    *reinterpret_cast<result_t*>(output + (row + r) * width + col) = result;
  }
}

template <int dims, int rows, typename Compare>
static void launch_outer_compare(TensorIteratorBase& iter, int columns) {
  constexpr auto kernel = &outer_compare_kernel<dims, rows, Compare>;
  constexpr int group_size = outer_compare_group_size<dims>;
  const auto width = iter.shape()[0];
  const auto height = iter.shape()[1];
  const auto vectors = width / outer_compare_vec;
  sycl::range<dims> global, local;
  if constexpr (dims == 3) {
    global = sycl::range<3>(iter.shape()[2], height / rows, vectors);
    local = sycl::range<3>(1, 1, group_size);
  } else {
    global = sycl::range<2>(height / rows, vectors);
    local = sycl::range<2>(1, group_size);
  }
  sycl_kernel_submit<kernel>(
      global,
      local,
      getCurrentXPUStream(),
      0,
      static_cast<const int64_t*>(iter.data_ptr(columns)),
      static_cast<const int64_t*>(iter.data_ptr(3 - columns)),
      static_cast<bool*>(iter.data_ptr(0)),
      width,
      height);
}

template <int dims, typename Compare>
static bool try_outer_compare(TensorIteratorBase& iter) {
  constexpr int tile_width = outer_compare_vec * outer_compare_group_size<dims>;
  if (iter.ndim() != dims || iter.shape()[1] % 8 != 0 ||
      iter.shape()[0] % tile_width != 0 || iter.dtype(0) != kBool ||
      iter.dtype(1) != kLong || iter.dtype(2) != kLong) {
    return false;
  }
  // Only symmetric comparisons can swap the row and column operands.
  constexpr bool symmetric =
      std::is_same_v<Compare, std::not_equal_to<int64_t>>;
  const int columns = symmetric && iter.strides(1)[0] == 0 ? 2 : 1;
  const auto x = iter.strides(columns);
  const auto y = iter.strides(3 - columns);
  constexpr int64_t bytes = sizeof(int64_t);
  // Each batch must contain two packed vectors, without padding or reuse.
  if (x[0] != bytes || x[1] != 0 || y[0] != 0 || y[1] != bytes) {
    return false;
  }
  const auto numel = iter.numel();
  if (numel < (1 << 20) || !iter.can_use_32bit_indexing() ||
      (dims == 3 &&
       (x[2] != iter.shape()[0] * bytes || y[2] != iter.shape()[1] * bytes)) ||
      !has_dense_output(iter, sizeof(bool)) ||
      reinterpret_cast<uintptr_t>(iter.data_ptr(columns)) %
          alignof(memory::aligned_vector<int64_t, outer_compare_vec>) ||
      reinterpret_cast<uintptr_t>(iter.data_ptr(0)) %
          alignof(memory::aligned_vector<bool, outer_compare_vec>) ||
      broadcast_overlaps_output(iter, iter.data_ptr(0), 1) ||
      broadcast_overlaps_output(iter, iter.data_ptr(0), 2) ||
      outer_compare_group_size<dims> > at::xpu::getDeviceMaxWorkGroupSize()) {
    return false;
  }
  // All batches launch together. Taller tiles trade parallelism for reuse.
  if (numel >= (1 << 22) && iter.shape()[1] % 16 == 0) {
    launch_outer_compare<dims, 16, Compare>(iter, columns);
  } else {
    launch_outer_compare<dims, 8, Compare>(iter, columns);
  }
  return true;
}

void ne_kernel(TensorIteratorBase& iter) {
  if (!try_outer_compare<3, std::not_equal_to<int64_t>>(iter)) {
    compare_eq_ne_kernel(iter, EqOpType::NE);
  }
}

void le_kernel(TensorIteratorBase& iter) {
  if (!try_outer_compare<2, std::less_equal<int64_t>>(iter)) {
    compare_kernel_with_scalars(iter, OpType::LE);
  }
}

void lt_kernel(TensorIteratorBase& iter) {
  compare_kernel_with_scalars(iter, OpType::LT);
}

} // namespace xpu
} // namespace native
} // namespace at
