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

#include <ATen/Dispatch.h>
#include <ATen/core/Tensor.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/UnfoldBackward.h>
#include <c10/core/ScalarType.h>
#include <comm/xpu_aten.h>

#include <ATen/native/xpu/sycl/KernelUtils.h>
#include <ATen/native/xpu/sycl/Loops.h>
#include <comm/SYCLContext.h>

#include <ATen/native/xpu/sycl/UnfoldBackwardKernels.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>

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
  auto& queue = getCurrentSYCLQueue();

  sycl_kernel_submit<kfn>(
      sycl::range<1>(global_range),
      sycl::range<1>(work_group_size),
      queue,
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

namespace {

// Branchless unsigned division by a runtime constant; valid for n <= INT32_MAX.
struct Div32 {
  uint32_t m = 1;
  uint32_t s = 0;
  Div32() = default;
  explicit Div32(uint32_t d) {
    uint32_t sh = 0;
    while (sh < 31 && (uint32_t(1) << sh) < d) {
      ++sh;
    }
    s = sh;
    uint64_t one = 1;
    m = static_cast<uint32_t>(((one << 32) * ((one << sh) - d)) / d + 1);
  }
  inline uint32_t div(uint32_t n) const {
    return (sycl::mul_hi(n, m) + n) >> s;
  }
};

constexpr int kBlockWG = 256;
constexpr int kSlmU4 = 512; // 8 KB of SLM per work-group
constexpr int kSlmBytes = kSlmU4 * 16;

template <typename scalar_t>
struct UnfoldBwdBlockKernel {
  static constexpr int VO = 16 / sizeof(scalar_t); // elements per 16 B unit
  static constexpr int LPL = kSlmU4 / kBlockWG; // 16 B loads per work-item

  [[sycl::reqd_sub_group_size(32)]] void operator()(sycl::nd_item<1> it) const {
    const int lid = static_cast<int>(it.get_local_id(0));
    const int64_t o0 = static_cast<int64_t>(it.get_group(0)) * nb_;
    const int nbk = static_cast<int>(sycl::min<int64_t>(nb_, O_ - o0));
    const int gelems = nbk * gblk_;
    const int oelems = nbk * oblk_;
    const scalar_t* gsrc = grad_ + o0 * gblk_;
    scalar_t* odst = out_ + o0 * oblk_;

    sycl::uint4* s4 =
        slm_.template get_multi_ptr<sycl::access::decorated::no>().get();
    scalar_t* s = reinterpret_cast<scalar_t*>(s4);

    // Phase 1: contiguous grad chunk -> SLM, all loads of a work-item before
    // its SLM stores.
    {
      const int g4 = gelems / VO;
      const sycl::uint4* gsrc4 = reinterpret_cast<const sycl::uint4*>(gsrc);
      sycl::uint4 v[LPL];
#pragma unroll
      for (int k = 0; k < LPL; ++k) {
        const int idx = lid + k * kBlockWG;
        if (idx < g4) {
          v[k] = gsrc4[idx];
        }
      }
#pragma unroll
      for (int k = 0; k < LPL; ++k) {
        const int idx = lid + k * kBlockWG;
        if (idx < g4) {
          s4[idx] = v[k];
        }
      }
      const int t =
          g4 * VO + lid; // element tail of a partial last chunk (< VO elements)
      if (lid < VO && t < gelems) {
        s[t] = gsrc[t];
      }
    }
    sycl::group_barrier(it.get_group());

    // Phase 2: each work-item produces VO consecutive grad_input elements per
    // unit.
    const int nunits = (oelems + VO - 1) / VO;
    sycl::uint4* odst4 = reinterpret_cast<sycl::uint4*>(odst);
    for (int u = lid; u < nunits; u += kBlockWG) {
      const uint32_t e0 = static_cast<uint32_t>(u) * VO;
      uint32_t o = div_dj_.div(e0);
      const uint32_t r = e0 - o * static_cast<uint32_t>(oblk_);
      uint32_t i = div_j_.div(r);
      uint32_t j = r - i * static_cast<uint32_t>(J_);
      int base = static_cast<int>(o) * gblk_ + static_cast<int>(j) * size_ +
          static_cast<int>(i);
      scalar_t res[VO];
#pragma unroll
      for (int v = 0; v < VO; ++v) {
        int fhi = sycl::min(static_cast<int>(div_step_.div(i)), F_ - 1);
        const int t = static_cast<int>(i) + step_ - size_;
        const int flo = t >= 0
            ? static_cast<int>(div_step_.div(static_cast<uint32_t>(t)))
            : 0;
        if (static_cast<int>(e0) + v >= oelems) {
          fhi = -1;
        }
        scalar_t acc = scalar_t(0);
        int idx = base + flo * fstride_;
        for (int f = flo; f <= fhi; ++f) {
          acc += s[idx];
          idx += fstride_;
        }
        res[v] = acc;
        ++j;
        base += size_;
        if (j == static_cast<uint32_t>(J_)) {
          j = 0;
          ++i;
          if (i == static_cast<uint32_t>(D_)) {
            i = 0;
            ++o;
          }
          base = static_cast<int>(o) * gblk_ + static_cast<int>(i);
        }
      }
      if (static_cast<int>(e0) + VO <= oelems) {
        sycl::uint4 w;
        std::memcpy(&w, res, sizeof(w));
        odst4[u] = w;
      } else {
#pragma unroll
        for (int v = 0; v < VO; ++v) {
          if (static_cast<int>(e0) + v < oelems) {
            odst[e0 + v] = res[v];
          }
        }
      }
    }
  }

  const scalar_t* grad_;
  scalar_t* out_;
  int64_t O_;
  int nb_;
  int gblk_; // F*J*size
  int oblk_; // D*J
  int J_, D_, F_, size_, step_;
  int fstride_; // J*size - step
  Div32 div_dj_, div_j_, div_step_;
  sycl::local_accessor<sycl::uint4, 1> slm_;
};

bool try_unfold_backward_fast_path(
    Tensor& grad_out,
    const Tensor& grad_in,
    int64_t dim,
    int64_t size,
    int64_t step) {
  // Fast path handles overlapping windows (0 < step < size) on contiguous,
  // non-aliased floating-point tensors without materializing expanded views.
  // All other cases (step >= size, expanded zero-stride or non-contiguous
  // grads, integer/bool/complex dtypes, or blocks exceeding SLM) fall back to
  // the upstream stride-aware implementation.
  if (step <= 0 || size <= 0 || step >= size) {
    return false;
  }
  if (!grad_in.is_contiguous() || !grad_out.is_contiguous() ||
      grad_out.is_alias_of(grad_in)) {
    return false;
  }
  const auto st = grad_in.scalar_type();
  if (grad_out.scalar_type() != st ||
      (st != at::kFloat && st != at::kDouble && st != at::kHalf &&
       st != at::kBFloat16)) {
    return false;
  }

  const int64_t nd = static_cast<int64_t>(grad_out.dim());
  if (nd <= 0 || grad_in.dim() != nd + 1) {
    return false;
  }
  const int64_t N = grad_out.numel();
  if (N == 0) {
    return true;
  }
  const int64_t es = grad_in.element_size();
  const int64_t vo = 16 / es;
  const int64_t i32max = std::numeric_limits<int32_t>::max();
  if (grad_in.numel() > i32max || N > i32max - vo) {
    return false;
  }

  int64_t O = 1;
  int64_t J = 1;
  for (int64_t d = 0; d < dim; ++d) {
    O *= grad_out.size(d);
  }
  for (int64_t d = dim + 1; d < nd; ++d) {
    J *= grad_out.size(d);
  }
  const int64_t D = grad_out.size(dim);
  if (size > D || step > i32max || size > i32max || D > i32max || J > i32max) {
    return false;
  }
  const int64_t F = (D - size) / step + 1;
  if (F <= 0 || F > i32max || grad_in.size(dim) != F ||
      grad_in.size(nd) != size) {
    return false;
  }
  if (J > i32max / size || D > i32max / J) {
    return false;
  }
  const int64_t js = J * size;
  if (F > i32max / js) {
    return false;
  }
  const int64_t gblk = F * js;
  if (gblk <= 0 || grad_in.numel() != O * gblk) {
    return false;
  }

  const int64_t gbytes = gblk * es;
  const int64_t obytes = D * J * es;
  if (gbytes > kSlmBytes || obytes <= 0) {
    return false;
  }
  const int64_t na = std::max<int64_t>(
      64 / std::gcd<int64_t>(64, obytes), 16 / std::gcd<int64_t>(16, gbytes));
  const int64_t nb = (kSlmBytes / gbytes) / na * na;
  const bool aligned =
      (reinterpret_cast<uintptr_t>(grad_in.const_data_ptr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(grad_out.data_ptr()) % 16 == 0);
  if (nb < 1 || !aligned) {
    return false;
  }

  auto& q = getCurrentSYCLQueue();
  const int64_t nchunks = (O + nb - 1) / nb;
  bool launched = false;
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, st, "unfold_backward_xpu_fast", [&] {
        using K = UnfoldBwdBlockKernel<scalar_t>;
        if (at::xpu::getKernelMaxWorkGroupSize<K>() < kBlockWG) {
          return;
        }
        const scalar_t* gp = grad_in.const_data_ptr<scalar_t>();
        scalar_t* op = grad_out.data_ptr<scalar_t>();
        q.submit([&](sycl::handler& cgh) {
          K k;
          k.grad_ = gp;
          k.out_ = op;
          k.O_ = O;
          k.nb_ = static_cast<int>(nb);
          k.gblk_ = static_cast<int>(gblk);
          k.oblk_ = static_cast<int>(D * J);
          k.J_ = static_cast<int>(J);
          k.D_ = static_cast<int>(D);
          k.F_ = static_cast<int>(F);
          k.size_ = static_cast<int>(size);
          k.step_ = static_cast<int>(step);
          k.fstride_ = static_cast<int>(js - step);
          k.div_dj_ = Div32(static_cast<uint32_t>(D * J));
          k.div_j_ = Div32(static_cast<uint32_t>(J));
          k.div_step_ = Div32(static_cast<uint32_t>(step));
          k.slm_ =
              sycl::local_accessor<sycl::uint4, 1>(sycl::range<1>(kSlmU4), cgh);
          cgh.parallel_for<K>(
              sycl::nd_range<1>(
                  sycl::range<1>(nchunks * kBlockWG), sycl::range<1>(kBlockWG)),
              k);
        });
        launched = true;
      });
  return launched;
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
  // expanded/non-contiguous gradients without materialization, step >= size,
  // and blocks exceeding the SLM budget.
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
