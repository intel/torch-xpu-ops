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

#define TORCH_ASSERT_ONLY_METHOD_OPERATORS

#include <ATen/Dispatch.h>
#include <ATen/core/Tensor.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/UnfoldBackward.h>
#include <c10/core/ScalarType.h>

#include <ATen/native/xpu/sycl/IntegerDivider.h>
#include <ATen/native/xpu/sycl/KernelUtils.h>
#include <ATen/native/xpu/sycl/Loops.h>
#include <ATen/native/xpu/sycl/MemoryAccessUtils.h>
#include <comm/SYCLContext.h>

#include <ATen/native/xpu/sycl/UnfoldBackwardKernels.h>

#include <algorithm>
#include <limits>

namespace at::native::xpu {

constexpr int n_elems_per_work_item = 4; // UNROLLED_ELEM_PER_WORK_ITEM;

template <int n_elems_per_work_item, typename func_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void unfold_backward_elementwise_kernel(
    int total_work_items,
    int total_n_elems,
    func_t f) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  int idx = item.get_global_linear_id();
  int stride = item.get_global_range(0);
  for (; idx < total_work_items; idx += stride) {
    int elem_idx = idx;
#pragma unroll
    for (int i = 0; i < n_elems_per_work_item; ++i) {
      if (elem_idx < total_n_elems) {
        f(elem_idx);
        elem_idx += total_work_items;
      }
    }
  }
}

template <int n_elems_per_work_item, typename func_t>
static void _launch_unfold_backward_kernel(int total_n_elems, func_t f) {
  TORCH_INTERNAL_ASSERT(
      total_n_elems >= 0 &&
      total_n_elems <=
          std::numeric_limits<int32_t>::max()); // INT_MAX when int32_t

  int total_work_items =
      (total_n_elems + n_elems_per_work_item - 1) / n_elems_per_work_item;
  constexpr auto kfn =
      unfold_backward_elementwise_kernel<n_elems_per_work_item, func_t>;
  int work_group_size = std::min<int>(
      total_work_items, at::xpu::getKernelMaxWorkGroupSize<kfn>());
  int64_t global_range =
      xpuKernelLoopGroupRange(total_work_items, work_group_size) *
      work_group_size;

  sycl_kernel_submit<kfn>(
      sycl::range<1>(global_range),
      sycl::range<1>(work_group_size),
      getCurrentXPUStream(),
      0,
      total_work_items,
      total_n_elems,
      f);
}

template <typename scalar_t, typename offset_calc_t>
struct UnfoldBackwardFunctor {
  void operator()(int i) const {
    auto offsets = offset_calc_.get(i);

    auto* grad_out_data =
        reinterpret_cast<scalar_t*>(grad_out_ptr_ + offsets[0]);
    auto* grad_in_data = reinterpret_cast<scalar_t*>(grad_in_ptr_ + offsets[1]);

    auto idx_dim = *reinterpret_cast<int64_t*>(idx_dim_ptr_ + offsets[2]);

    // left_fold potentially intersecting with idx_dim
    // is either (idx_dim - size) / step or the next integer.
    int64_t left_fold_idx = (idx_dim > size_) ? (idx_dim - size_) / step_ : 0;
    if (!(left_fold_idx * step_ <= idx_dim &&
          idx_dim < left_fold_idx * step_ + size_)) {
      ++left_fold_idx;
    }

    auto right_fold_idx = idx_dim / step_;
    right_fold_idx = (right_fold_idx >= grad_in_dim_size_)
        ? (grad_in_dim_size_ - 1)
        : right_fold_idx;

    for (auto fold_idx = left_fold_idx; fold_idx <= right_fold_idx;
         ++fold_idx) {
      auto idx_last_dim = idx_dim - fold_idx * step_;
      *grad_out_data += grad_in_data
          [fold_idx * grad_in_dim_stride_ +
           idx_last_dim * grad_in_last_dim_stride_];
    }
  }

  UnfoldBackwardFunctor(
      char* grad_out_ptr,
      char* grad_in_ptr,
      char* idx_dim_ptr,
      offset_calc_t offset_calc,
      int64_t size,
      int64_t step,
      int64_t grad_in_dim_stride,
      int64_t grad_in_last_dim_stride,
      int64_t grad_in_dim_size)
      : grad_out_ptr_(grad_out_ptr),
        grad_in_ptr_(grad_in_ptr),
        idx_dim_ptr_(idx_dim_ptr),
        offset_calc_(offset_calc),
        size_(size),
        step_(step),
        grad_in_dim_stride_(grad_in_dim_stride),
        grad_in_last_dim_stride_(grad_in_last_dim_stride),
        grad_in_dim_size_(grad_in_dim_size) {}

 private:
  char* grad_out_ptr_;
  char* grad_in_ptr_;
  char* idx_dim_ptr_;
  offset_calc_t offset_calc_;
  int64_t size_;
  int64_t step_;
  int64_t grad_in_dim_stride_;
  int64_t grad_in_last_dim_stride_;
  int64_t grad_in_dim_size_;
};

template <typename scalar_t>
void _unfold_backward_internal_kernel(
    TensorIterator& iter,
    int64_t size,
    int64_t step,
    int64_t grad_in_dim_stride,
    int64_t grad_in_last_dim_stride,
    int64_t grad_in_dim_size) {
  if (iter.numel() == 0) {
    return;
  }

  if (!iter.can_use_32bit_indexing()) {
    for (auto& sub_iter : iter.with_32bit_indexing()) {
      _unfold_backward_internal_kernel<scalar_t>(
          sub_iter,
          size,
          step,
          grad_in_dim_stride,
          grad_in_last_dim_stride,
          grad_in_dim_size);
    }
    return;
  }

  char* grad_out_ptr = reinterpret_cast<char*>(iter.data_ptr(0));
  char* grad_in_ptr = reinterpret_cast<char*>(iter.data_ptr(1));
  char* idx_dim_ptr = reinterpret_cast<char*>(iter.data_ptr(2));

  auto offset_calc = make_offset_calculator<3>(iter);

  // The algorithm is: for each index in grad_out find
  // the elements contributing to it and sum them up.
  // Note: the algorithm does not require any synchronization.
  UnfoldBackwardFunctor<scalar_t, decltype(offset_calc)> loop(
      grad_out_ptr,
      grad_in_ptr,
      idx_dim_ptr,
      offset_calc,
      size,
      step,
      grad_in_dim_stride,
      grad_in_last_dim_stride,
      grad_in_dim_size);

  _launch_unfold_backward_kernel<n_elems_per_work_item>(iter.numel(), loop);
}

// Output-stationary vectorized kernel for overlapping contiguous unfold
// backward (0 < step < size). Each work-item computes kVecElems (16 bytes) of
// consecutive grad_out elements, decodes (outer_idx, dim_idx, inner_idx) once
// per vector using 32-bit IntDivider, reads grad_in directly through L1/L3
// cache (no SLM staging or work-group barrier, no block-size cap), accumulates
// overlapping windows in ascending fold order in scalar_t (bitwise identical to
// the generic fallback), and emits a single 16-byte aligned_vector store.
template <typename scalar_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void unfold_backward_vectorized_kernel_impl(
    const scalar_t* grad_in,
    scalar_t* grad_out,
    uint32_t output_numel,
    uint32_t num_vec_units,
    uint32_t dim_size,
    uint32_t inner_size,
    uint32_t num_windows,
    uint32_t window_size,
    uint32_t window_step,
    uint32_t grad_outer_stride,
    uint32_t window_fold_stride,
    at::detail::IntDivider<uint32_t> div_outer_block,
    at::detail::IntDivider<uint32_t> div_inner_size,
    at::detail::IntDivider<uint32_t> div_step) {
  constexpr int kVecElems = 16 / sizeof(scalar_t);
  using vec_t = memory::aligned_vector<scalar_t, kVecElems>;

  auto item = syclext::this_work_item::get_nd_item<1>();
  auto* grad_out_vec = reinterpret_cast<vec_t*>(grad_out);
  const uint32_t grid_stride = static_cast<uint32_t>(item.get_global_range(0));

  for (uint32_t unit_idx = static_cast<uint32_t>(item.get_global_linear_id());
       unit_idx < num_vec_units;
       unit_idx += grid_stride) {
    const uint32_t elem_start = unit_idx * kVecElems;
    const auto outer_dm = div_outer_block.divmod(elem_start);
    uint32_t outer_idx = outer_dm.div;
    const auto dim_dm = div_inner_size.divmod(outer_dm.mod);
    uint32_t dim_idx = dim_dm.div;
    uint32_t inner_idx = dim_dm.mod;

    uint32_t grad_base =
        outer_idx * grad_outer_stride + inner_idx * window_size + dim_idx;

    vec_t out_vec;
#pragma unroll
    for (int v = 0; v < kVecElems; ++v) {
      scalar_t acc = static_cast<scalar_t>(0);
      if (elem_start + static_cast<uint32_t>(v) < output_numel) {
        const int last_fold = sycl::min(
            static_cast<int>(div_step.div(dim_idx)),
            static_cast<int>(num_windows) - 1);
        const int start_offset = static_cast<int>(dim_idx) -
            static_cast<int>(window_size - window_step);
        const int first_fold = start_offset >= 0
            ? static_cast<int>(
                  div_step.div(static_cast<uint32_t>(start_offset)))
            : 0;
        if (first_fold <= last_fold) {
          uint32_t grad_idx = grad_base +
              static_cast<uint32_t>(first_fold) * window_fold_stride;
          for (int fold = first_fold; fold <= last_fold; ++fold) {
            acc += grad_in[grad_idx];
            grad_idx += window_fold_stride;
          }
        }
      }
      out_vec[v] = acc;

      ++inner_idx;
      grad_base += window_size;
      if (inner_idx == inner_size) {
        inner_idx = 0;
        ++dim_idx;
        if (dim_idx == dim_size) {
          dim_idx = 0;
          ++outer_idx;
        }
        grad_base = outer_idx * grad_outer_stride + dim_idx;
      }
    }

    if (elem_start + static_cast<uint32_t>(kVecElems) <= output_numel) {
      grad_out_vec[unit_idx] = out_vec;
    } else {
#pragma unroll
      for (int v = 0; v < kVecElems; ++v) {
        const uint32_t out_idx = elem_start + static_cast<uint32_t>(v);
        if (out_idx < output_numel) {
          grad_out[out_idx] = out_vec[v];
        }
      }
    }
  }
}

namespace {

bool try_unfold_backward_fast_path(
    Tensor& grad_out,
    const Tensor& grad_in,
    int64_t dim,
    int64_t size,
    int64_t step) {
  // Fast path handles overlapping windows (0 < step < size) on contiguous,
  // non-aliased floating-point tensors without materializing expanded views.
  // All other cases (expanded zero-stride or non-contiguous grads,
  // integer/bool/complex dtypes, or >32-bit indexing) fall back to the
  // stride-aware TensorIterator kernel. The step >= size check below is a
  // defensive guard (upstream at::native::unfold_backward handles step >= size
  // via copy_ before dispatching this stub).
  if (step <= 0 || size <= 0 || step >= size) {
    return false;
  }
  if (!grad_in.is_contiguous() || !grad_out.is_contiguous() ||
      grad_out.is_alias_of(grad_in)) {
    return false;
  }
  const auto dtype = grad_in.scalar_type();
  if (grad_out.scalar_type() != dtype ||
      (dtype != at::kFloat && dtype != at::kDouble && dtype != at::kHalf &&
       dtype != at::kBFloat16)) {
    return false;
  }

  const int64_t out_ndim = static_cast<int64_t>(grad_out.dim());
  if (out_ndim <= 0 || grad_in.dim() != out_ndim + 1) {
    return false;
  }

  // Verify every axis matches (returning false on mismatch so TensorIterator
  // handles legitimate singleton broadcasting or reports shape errors).
  for (int64_t d = 0; d < dim; ++d) {
    if (grad_in.size(d) != grad_out.size(d)) {
      return false;
    }
  }
  for (int64_t d = dim + 1; d < out_ndim; ++d) {
    if (grad_in.size(d) != grad_out.size(d)) {
      return false;
    }
  }
  const int64_t dim_size = grad_out.size(dim);
  if (size > dim_size) {
    return false;
  }
  const int64_t num_windows = (dim_size - size) / step + 1;
  if (num_windows <= 0 || grad_in.size(dim) != num_windows ||
      grad_in.size(out_ndim) != size) {
    return false;
  }

  const int64_t output_numel = grad_out.numel();
  if (output_numel == 0) {
    return true;
  }
  const int64_t elem_bytes = grad_in.element_size();
  const int64_t vec_elems = 16 / elem_bytes;
  const int64_t max_int32 = std::numeric_limits<int32_t>::max();
  if (grad_in.numel() > max_int32 || output_numel > max_int32 - vec_elems) {
    return false;
  }
  // Defensive check for 16-byte aligned_vector stores (public
  // at::native::unfold_backward allocates a fresh 16-byte-aligned grad_out).
  if (reinterpret_cast<uintptr_t>(grad_out.data_ptr()) % 16 != 0) {
    return false;
  }

  int64_t outer_size = 1;
  int64_t inner_size = 1;
  for (int64_t d = 0; d < dim; ++d) {
    outer_size *= grad_out.size(d);
  }
  for (int64_t d = dim + 1; d < out_ndim; ++d) {
    inner_size *= grad_out.size(d);
  }

  if (step > max_int32 || size > max_int32 || dim_size > max_int32 ||
      inner_size > max_int32 || num_windows > max_int32) {
    return false;
  }
  if (inner_size > max_int32 / size || dim_size > max_int32 / inner_size) {
    return false;
  }
  const int64_t window_stride = inner_size * size;
  if (num_windows > max_int32 / window_stride) {
    return false;
  }
  const int64_t grad_outer_stride = num_windows * window_stride;
  const int64_t outer_block_size = dim_size * inner_size;
  if (grad_outer_stride <= 0 ||
      grad_in.numel() != outer_size * grad_outer_stride) {
    return false;
  }

  const int64_t num_vec_units = (output_numel + vec_elems - 1) / vec_elems;
  const int64_t window_fold_stride = window_stride - step;
  const auto div_outer_block =
      at::detail::IntDivider<uint32_t>(static_cast<uint32_t>(outer_block_size));
  const auto div_inner_size =
      at::detail::IntDivider<uint32_t>(static_cast<uint32_t>(inner_size));
  const auto div_step =
      at::detail::IntDivider<uint32_t>(static_cast<uint32_t>(step));

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, dtype, "unfold_backward_xpu_vectorized", [&] {
        constexpr auto kfn = unfold_backward_vectorized_kernel_impl<scalar_t>;
        const int64_t max_wg =
            static_cast<int64_t>(at::xpu::getKernelMaxWorkGroupSize<kfn>());
        const int64_t work_group_size = std::min<int64_t>(256, max_wg);
        // Scale grid cap with device concurrency while bounding launch size.
        const int64_t max_work_items =
            static_cast<int64_t>(at::xpu::getDeviceMaxWorkItems()) * 8;
        const int64_t global_range =
            xpuKernelLoopGroupRange(
                num_vec_units, work_group_size, max_work_items) *
            work_group_size;
        sycl_kernel_submit<kfn>(
            global_range,
            work_group_size,
            getCurrentXPUStream(),
            0,
            grad_in.const_data_ptr<scalar_t>(),
            grad_out.mutable_data_ptr<scalar_t>(),
            static_cast<uint32_t>(output_numel),
            static_cast<uint32_t>(num_vec_units),
            static_cast<uint32_t>(dim_size),
            static_cast<uint32_t>(inner_size),
            static_cast<uint32_t>(num_windows),
            static_cast<uint32_t>(size),
            static_cast<uint32_t>(step),
            static_cast<uint32_t>(grad_outer_stride),
            static_cast<uint32_t>(window_fold_stride),
            div_outer_block,
            div_inner_size,
            div_step);
      });
  return true;
}

} // namespace

void unfold_backward_kernel(
    Tensor& grad_out,
    const Tensor& grad_in,
    int64_t dim,
    int64_t size,
    int64_t step) {
  dim = maybe_wrap_dim(dim, grad_out.dim());

  if (try_unfold_backward_fast_path(grad_out, grad_in, dim, size, step)) {
    return;
  }

  // Fallback: upstream stride-aware implementation supporting all dtypes,
  // expanded/non-contiguous gradients without materialization, and inputs
  // requiring 64-bit indexing.
  auto last_dim = maybe_wrap_dim(-1, grad_in.dim());

  auto grad_in_dim_stride = ensure_nonempty_stride(grad_in, dim);
  auto grad_in_last_dim_stride = ensure_nonempty_stride(grad_in, last_dim);
  auto grad_in_dim_size = ensure_nonempty_size(grad_in, dim);

  TensorIterator iter = _make_unfold_backward_iter_over_grad_out(
      grad_out, grad_in, dim, size, step);

  AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(
      at::ScalarType::Half,
      at::ScalarType::Bool,
      at::ScalarType::BFloat16,
      iter.dtype(),
      "unfold_backward_xpu",
      [&] {
        _unfold_backward_internal_kernel<scalar_t>(
            iter,
            size,
            step,
            grad_in_dim_stride,
            grad_in_last_dim_stride,
            grad_in_dim_size);
      });
}
} // namespace at::native::xpu
