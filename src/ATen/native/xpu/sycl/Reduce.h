/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#pragma once

#include <ATen/OpMathType.h>
#include <ATen/core/Array.h>
#include <ATen/detail/FunctionTraits.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/xpu/sycl/Loops.h>
#include <ATen/native/xpu/sycl/MemoryAccess.h>
#include <ATen/native/xpu/sycl/MemoryAccessUtils.h>
#include <ATen/native/xpu/sycl/OffsetCalculator.h>
#include <ATen/native/xpu/sycl/ReduceLayout.h>
#include <ATen/ops/empty.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/Allocator.h>
#include <c10/macros/Macros.h>
#include <c10/util/Load.h>
#include <comm/SYCLContext.h>
#include <comm/XPUPair.h>
#include <functional>
#include <iosfwd>
#include <memory>
#include <numeric>
#include <type_traits>
#include <utility>

namespace at {
namespace native {
namespace xpu {

using namespace at::xpu;
using at::detail::Array;

template <typename T>
inline constexpr bool is_xpu_pair_v = false;
template <typename T1, typename T2>
inline constexpr bool is_xpu_pair_v<at::xpu::pair<T1, T2>> = true;

namespace detail {

template <class T, class = void>
struct get_native_sycl_op {
  using type = void;
};
template <class T>
struct get_native_sycl_op<T, std::void_t<typename T::native_sycl_op>> {
  using type = typename T::native_sycl_op;
};
template <class T>
using native_sycl_op_t = typename get_native_sycl_op<T>::type;

template <class arg_t, class CombineFunc, class NativeOp, int out_vec_sz>
void subgroup_tree_reduce(
    sycl::sub_group sg,
    at::detail::Array<arg_t, out_vec_sz>& value,
    CombineFunc combine) {
  constexpr bool is_fast_path_supported =
      std::is_same_v<NativeOp, sycl::plus<arg_t>> &&
      std::is_arithmetic_v<arg_t> && !std::is_same_v<arg_t, bool>;

  if constexpr (is_fast_path_supported) {
#pragma unroll(out_vec_sz)
    for (int i = 0; i < out_vec_sz; ++i) {
      value[i] = sycl::reduce_over_group(sg, value[i], NativeOp{});
    }
  } else {
    int sg_size = sg.get_local_range()[0];
    for (int offset = 1; offset < sg_size; offset <<= 1) {
#pragma unroll(out_vec_sz)
      for (int i = 0; i < out_vec_sz; ++i) {
        arg_t other = sycl::shift_group_left(sg, value[i], offset);
        value[i] = combine(value[i], other);
      }
    }
  }
}

template <
    class arg_t,
    class item_t,
    class CombineFunc,
    class NativeOp = void,
    int out_vec_sz = 1>
inline at::detail::Array<arg_t, out_vec_sz> group_reduce(
    item_t item,
    int wg_size,
    char* shared,
    at::detail::Array<arg_t, out_vec_sz> value,
    CombineFunc combine,
    arg_t ident) {
  using vec_t = at::detail::Array<arg_t, out_vec_sz>;
  vec_t* shared_ = reinterpret_cast<vec_t*>(shared);
  int l_x = item.get_local_linear_id();
  // int dim_x = wg_size;
  auto sg = item.get_sub_group();
  int sg_size = sg.get_local_range()[0];
  int sg_lid = sg.get_local_linear_id();
  int sg_gid = sg.get_group_linear_id();
  int sg_range = sg.get_group_range()[0];
  // group reduce requests workgroup size is multiple of subgroup size
  SYCL_KERNEL_ASSERT(wg_size % sg_size == 0);

  // tree reduce in subgroup
  subgroup_tree_reduce<arg_t, CombineFunc, NativeOp, out_vec_sz>(
      sg, value, combine);

  if (sg_lid == 0) {
    shared_[sg_gid] = value;
  }
  sycl::group_barrier(item.get_group());

  if (sg_range <= sg_size) {
    // Reduce the sg_range partials within sub-group 0. Every lane joins the
    // shift_group_left collective (convergent -> no UB); lanes >= sg_range feed
    // the identity, a no-op under combine, so lane 0 gets the full reduction.
    // A per-lane guard on the collective would diverge when sg_range < sg_size.
    if (sg_gid == 0) {
#pragma unroll(out_vec_sz)
      for (int i = 0; i < out_vec_sz; ++i) {
        value[i] = (sg_lid < sg_range) ? shared_[sg_lid][i] : ident;
      }
      // subgroup tree reduce
      subgroup_tree_reduce<arg_t, CombineFunc, NativeOp, out_vec_sz>(
          sg, value, combine);
    }
  } else {
    // work item tree reduce
    if (l_x < sg_range) {
      value = shared_[l_x];
    }

    for (int offset = sg_range / 2; offset > 0; offset >>= 1) {
      if ((int)l_x < offset) {
        vec_t other = shared_[l_x + offset];
#pragma unroll(out_vec_sz)
        for (int i = 0; i < out_vec_sz; ++i) {
          value[i] = combine(value[i], other[i]);
        }
        shared_[l_x] = value;
      }
      sycl::group_barrier(item.get_group());
    }
  }
  return value;
}

template <class arg_t, class item_t, class CombineFunc, int out_vec_sz = 1>
inline at::detail::Array<arg_t, out_vec_sz> group_x_reduce(
    item_t item,
    char* shared,
    at::detail::Array<arg_t, out_vec_sz> value,
    CombineFunc combine) {
  using vec_t = at::detail::Array<arg_t, out_vec_sz>;
  vec_t* shared_ = reinterpret_cast<vec_t*>(shared);
  int l_x = item.get_local_id(1), l_y = item.get_local_id(0);
  int g_x = item.get_local_range(1);
  int dim_x = g_x;
  auto sg = item.get_sub_group();
  int sg_size = sg.get_local_range()[0];

  if (dim_x > sg_size) {
    int base = l_x + l_y * g_x;
    shared_[base] = value;
    for (int offset = dim_x / 2; offset >= sg_size; offset >>= 1) {
      sycl::group_barrier(item.get_group());
      if (l_x < offset && l_x + offset < g_x) {
        vec_t other = shared_[base + offset];
#pragma unroll(out_vec_sz)
        for (int i = 0; i < out_vec_sz; ++i) {
          value[i] = combine(value[i], other[i]);
        }
        shared_[base] = value;
      }
    }
    dim_x = sg_size;
  }

  // sub-group reduction
  // when dim_x < sg_size, a single sub-group may span multiple rows
  // and each row needs an independent x-direction reduction
  for (int offset = 1; offset < dim_x; offset <<= 1) {
#pragma unroll(out_vec_sz)
    for (int i = 0; i < out_vec_sz; ++i) {
      arg_t other = sycl::shift_group_left(sg, value[i], offset);
      value[i] = combine(value[i], other);
    }
  }
  return value;
}

template <class arg_t, class item_t, class CombineFunc, int out_vec_sz = 1>
inline at::detail::Array<arg_t, out_vec_sz> group_y_reduce(
    item_t item,
    char* shared,
    at::detail::Array<arg_t, out_vec_sz> value,
    CombineFunc combine) {
  using vec_t = at::detail::Array<arg_t, out_vec_sz>;
  vec_t* shared_ = reinterpret_cast<vec_t*>(shared);
  int l_x = item.get_local_id(1), l_y = item.get_local_id(0);
  int g_x = item.get_local_range(1);
  int dim_y = item.get_local_range(0);

  auto slm_off = [l_x, l_y, g_x](int off) -> int {
    return l_x + (l_y + off) * g_x;
  };

  shared_[slm_off(0)] = value;
  for (int offset = dim_y / 2; offset > 0; offset >>= 1) {
    sycl::group_barrier(item.get_group());
    if (l_y < offset && l_y + offset < dim_y) {
      vec_t other = shared_[slm_off(offset)];
#pragma unroll(out_vec_sz)
      for (int i = 0; i < out_vec_sz; ++i) {
        value[i] = combine(value[i], other[i]);
      }
      shared_[slm_off(0)] = value;
    }
  }
  return value;
}

template <typename scalar_t>
inline uint32_t inner_slm_swizzle_index(uint32_t idx, uint32_t mask) {
  if constexpr (sizeof(scalar_t) == 1) {
    return idx ^ (((idx >> 7) & mask) << 2);
  } else if constexpr (sizeof(scalar_t) == 2) {
    return idx ^ (((idx >> 6) & mask) << 1);
  } else if constexpr (sizeof(scalar_t) == 4) {
    return idx ^ ((idx >> 5) & mask);
  } else if constexpr (sizeof(scalar_t) == 8) {
    return idx ^ ((idx >> 4) & mask);
  } else if constexpr (sizeof(scalar_t) == 16) {
    return idx ^ ((idx >> 3) & mask);
  } else {
    return idx;
  }
}

inline OffsetCalculator<2, uint32_t> make_batch_offset_calculator(
    const ReductionProblem& prob,
    int vec_size = 1) {
  int64_t sizes[MAX_DIMS];
  int64_t in_s[MAX_DIMS];
  int64_t out_s[MAX_DIMS];
  for (int i = 0; i < prob.num_batch_dims; ++i) {
    sizes[i] = prob.batch_dims[i].size;
    in_s[i] = prob.batch_dims[i].in_stride / vec_size;
    out_s[i] = prob.batch_dims[i].out_stride / vec_size;
  }
  const int64_t* strides[] = {in_s, out_s};
  return OffsetCalculator<2, uint32_t>(prob.num_batch_dims, sizes, strides);
}

inline OffsetCalculator<1, uint32_t> make_m_out_offset_calculator(
    const ReductionProblem& prob) {
  int64_t sizes[MAX_DIMS];
  int64_t out_s[MAX_DIMS];
  for (int i = 0; i < prob.m_out_dims_count; ++i) {
    sizes[i] = prob.m_out_dims[i].size;
    out_s[i] = prob.m_out_dims[i].out_stride;
  }
  const int64_t* strides[] = {out_s};
  return OffsetCalculator<1, uint32_t>(prob.m_out_dims_count, sizes, strides);
}

struct InnerSlmReduceLayout {
  uint32_t num_rows;
  uint32_t reduction;
  uint32_t out_stride_m;
  uint32_t slm_stride_elems;
  uint32_t slm_swizzle_mask;
  OffsetCalculator<1, uint32_t> out_offsets;
};

// Class A (InnerContiguous) SLM row-staging kernel: each subgroup (size 32)
// stages 32 contiguous rows of length R through bank-conflict-mitigated SLM
// (Shared Local Memory) so global reads along R and global writes across 32
// rows are coalesced with only a subgroup barrier.
template <typename scalar_t, typename out_t, typename acc_t, typename ops_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (syclexp::sub_group_size<kReduceSubGroupSize>))
void inner_row_slm_reduce_kernel(
    InnerSlmReduceLayout layout,
    const scalar_t* input,
    out_t* output,
    const ops_t ops,
    acc_t ident) {
  const auto item = syclext::this_work_item::get_nd_item<1>();
  const auto sg = item.get_sub_group();
  const uint32_t sg_id = sg.get_group_linear_id();
  const uint32_t lane = sg.get_local_linear_id();

  const uint32_t row_base =
      item.get_group(0) * kInnerSlmWorkItems + sg_id * kReduceSubGroupSize;
  if (row_base >= layout.num_rows) {
    return;
  }
  const uint32_t rows_in_sg = layout.num_rows - row_base < kReduceSubGroupSize
      ? (layout.num_rows - row_base)
      : kReduceSubGroupSize;
  const uint32_t R = layout.reduction;
  const uint32_t total_elems = rows_in_sg * R;
  const uint32_t mask = layout.slm_swizzle_mask;
  auto* slm = static_cast<scalar_t*>(syclexp::get_work_group_scratch_memory()) +
      sg_id * layout.slm_stride_elems;

  const auto* src = input + row_base * R;
  for (uint32_t i = lane; i < total_elems; i += kReduceSubGroupSize) {
    slm[inner_slm_swizzle_index<scalar_t>(i, mask)] = c10::load(src + i);
  }
  sycl::group_barrier(sg);

  if (lane < rows_in_sg) {
    const uint32_t base = lane * R;
    acc_t val = ident;
    for (uint32_t r = 0; r < R; ++r) {
      val = ops.reduce(
          val, slm[inner_slm_swizzle_index<scalar_t>(base + r, mask)], r);
    }
    const uint32_t row = row_base + lane;
    const uint32_t out_off = (layout.out_offsets.dims == 0)
        ? (row * layout.out_stride_m)
        : layout.out_offsets.get(row)[0];
    output[out_off] = ops.project(val);
  }
}

struct InnerSgLinearLayout {
  uint32_t total_rows;
  uint32_t reduction;
  uint32_t rows_per_group;
  uint32_t in_stride_m;
  uint32_t out_stride_m;
};

struct InnerSgStridedLayout {
  uint32_t total_rows;
  uint32_t reduction;
  uint32_t rows_per_group;
  uint32_t in_stride_m;
  uint32_t out_stride_m;
  at::detail::IntDivider<uint32_t> m_divider;
  // Single unified OffsetCalculator: holds batch_dims (in, out) when
  // has_batch_dims is true, or m_out_dims (out, 0) when false (they are
  // mutually exclusive in ReductionProblem).
  OffsetCalculator<2, uint32_t> offsets;
  bool has_batch_dims;
};

inline OffsetCalculator<2, uint32_t> make_m_out_offset_calculator_2(
    const ReductionProblem& prob) {
  int64_t sizes[MAX_DIMS];
  int64_t out_s[MAX_DIMS];
  int64_t zero_s[MAX_DIMS];
  for (int i = 0; i < prob.m_out_dims_count; ++i) {
    sizes[i] = prob.m_out_dims[i].size;
    out_s[i] = prob.m_out_dims[i].out_stride;
    zero_s[i] = 0;
  }
  const int64_t* strides[] = {out_s, zero_s};
  return OffsetCalculator<2, uint32_t>(prob.m_out_dims_count, sizes, strides);
}

// Shared implementation for Class A (InnerContiguous) subgroup-per-row kernels:
// each subgroup (size 32) reduces one row at a time using coalesced 32-element
// loads and subgroup_tree_reduce with zero SLM.
template <
    bool LinearOnly,
    typename LayoutT,
    typename scalar_t,
    typename out_t,
    typename acc_t,
    typename ops_t>
inline void inner_row_sg_reduce_impl(
    const LayoutT& layout,
    const scalar_t* input,
    out_t* output,
    const ops_t& ops,
    acc_t ident) {
  constexpr uint32_t kSubGroupNum = kInnerSgWorkItems / kReduceSubGroupSize;
  const auto item = syclext::this_work_item::get_nd_item<1>();
  const auto sg = item.get_sub_group();
  const uint32_t sg_id = sg.get_group_linear_id();
  const uint32_t lane = sg.get_local_linear_id();

  const uint32_t row_base = item.get_group(0) * layout.rows_per_group;
  const uint32_t row_end = row_base + layout.rows_per_group < layout.total_rows
      ? (row_base + layout.rows_per_group)
      : layout.total_rows;

  auto combine = [&](acc_t a, acc_t b) { return ops.combine(a, b); };

  for (uint32_t row = row_base + sg_id; row < row_end; row += kSubGroupNum) {
    uint32_t in_base = 0;
    uint32_t out_off = 0;
    if constexpr (LinearOnly) {
      in_base = row * layout.in_stride_m;
    } else {
      if (layout.has_batch_dims) {
        auto dm = layout.m_divider.divmod(row);
        auto bo = layout.offsets.get(dm.div);
        in_base = bo[0] + dm.mod * layout.in_stride_m;
        out_off = bo[1] + dm.mod * layout.out_stride_m;
      } else {
        in_base = row * layout.in_stride_m;
      }
    }

    acc_t val = ident;
    if (lane < layout.reduction) {
      const auto* src = input + in_base;
      val = ops.reduce(ident, c10::load(src + lane), lane);
      for (uint32_t r = lane + kReduceSubGroupSize; r < layout.reduction;
           r += kReduceSubGroupSize) {
        val = ops.reduce(val, c10::load(src + r), r);
      }
    }
    at::detail::Array<acc_t, 1> val_arr{val};
    subgroup_tree_reduce<acc_t, decltype(combine), native_sycl_op_t<ops_t>, 1>(
        sg, val_arr, combine);
    if (lane == 0) {
      if constexpr (LinearOnly) {
        out_off = row * layout.out_stride_m;
      } else if (!layout.has_batch_dims) {
        out_off = layout.offsets.get(row)[0];
      }
      output[out_off] = ops.project(val_arr[0]);
    }
  }
}

// Fast linear-only Class A subgroup-per-row kernel (20-byte layout, zero
// OffsetCalculator/IntDivider overhead for dense, sliced, and
// broadcast-parallel inner reductions).
template <typename scalar_t, typename out_t, typename acc_t, typename ops_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (syclexp::sub_group_size<kReduceSubGroupSize>))
void inner_row_sg_linear_reduce_kernel(
    InnerSgLinearLayout layout,
    const scalar_t* input,
    out_t* output,
    const ops_t ops,
    acc_t ident) {
  inner_row_sg_reduce_impl<true>(layout, input, output, ops, ident);
}

// General Class A subgroup-per-row kernel for batched or permuted-output inner
// layouts using a single unified OffsetCalculator.
template <typename scalar_t, typename out_t, typename acc_t, typename ops_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (syclexp::sub_group_size<kReduceSubGroupSize>))
void inner_row_sg_strided_reduce_kernel(
    InnerSgStridedLayout layout,
    const scalar_t* input,
    out_t* output,
    const ops_t ops,
    acc_t ident) {
  inner_row_sg_reduce_impl<false>(layout, input, output, ops, ident);
}

struct OuterAlignedReduceLayout {
  uint32_t total_vecs;
  uint32_t M;
  uint32_t reduction;
  uint32_t in_stride_r_vec;
  uint32_t in_stride_m_vec;
  uint32_t out_stride_m_vec;
  at::detail::IntDivider<uint32_t> k_vec_divider;
  at::detail::IntDivider<uint32_t> m_divider;
  OffsetCalculator<2, uint32_t> batch_offsets_vec;
};

// Class B (OuterAligned) direct register-accumulation kernel: each work-item
// reduces VecSize contiguous outputs along K with coalesced/vectorized loads
// and stores, zero SLM, zero barriers, and one accumulator per output.
template <
    int VecSize,
    typename scalar_t,
    typename out_t,
    typename acc_t,
    typename ops_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (syclexp::sub_group_size<kReduceSubGroupSize>))
void outer_aligned_reduce_kernel(
    OuterAlignedReduceLayout layout,
    const scalar_t* input,
    out_t* output,
    const ops_t ops,
    acc_t ident) {
  const auto item = syclext::this_work_item::get_nd_item<1>();
  const uint32_t idx = item.get_global_linear_id();
  if (idx >= layout.total_vecs) {
    return;
  }

  uint32_t in_base_vec = idx;
  uint32_t out_off_vec = idx;
  if (layout.M > 1 || layout.batch_offsets_vec.dims > 0) {
    auto dmk = layout.k_vec_divider.divmod(idx);
    const uint32_t k_vec = dmk.mod;
    const uint32_t bm = dmk.div;
    if (layout.batch_offsets_vec.dims == 0) {
      in_base_vec = bm * layout.in_stride_m_vec + k_vec;
      out_off_vec = bm * layout.out_stride_m_vec + k_vec;
    } else {
      auto dmb = layout.m_divider.divmod(bm);
      auto bo = layout.batch_offsets_vec.get(dmb.div);
      in_base_vec = bo[0] + dmb.mod * layout.in_stride_m_vec + k_vec;
      out_off_vec = bo[1] + dmb.mod * layout.out_stride_m_vec + k_vec;
    }
  }

  if constexpr (VecSize == 1) {
    const scalar_t* src = input + in_base_vec;
    acc_t acc = ident;
    for (uint32_t r = 0; r < layout.reduction; ++r) {
      acc = ops.reduce(acc, c10::load(src), r);
      src += layout.in_stride_r_vec;
    }
    output[out_off_vec] = ops.project(acc);
  } else {
    using out_vec_t = at::native::memory::aligned_vector<out_t, VecSize>;
    acc_t acc[VecSize];
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      acc[i] = ident;
    }
    uint32_t off = in_base_vec;
    for (uint32_t r = 0; r < layout.reduction; ++r) {
      const auto v = at::native::memory::load_vector<VecSize>(input, off);
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        acc[i] = ops.reduce(acc[i], v[i], r);
      }
      off += layout.in_stride_r_vec;
    }
    out_vec_t out_v;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      out_v[i] = ops.project(acc[i]);
    }
    reinterpret_cast<out_vec_t*>(output)[out_off_vec] = out_v;
  }
}

struct TransposeReduceLayout {
  uint32_t rows;
  uint32_t cols;
  uint32_t reduction;
  uint32_t in_row_stride;
  uint32_t in_reduce_stride;
  uint32_t out_col_stride;
  uint32_t in_batch_stride;
  uint32_t out_batch_stride;
  bool linear_batch;
  OffsetCalculator<2, uint32_t> batch_offsets;
};

// Class C (OuterTransposed) SLM tiled transpose kernel: each work-group (4 or 8
// subgroups of size 32, selected in configure_kernel) reduces a 32x32 tile
// coalesced along input axis K into padded SLM (Shared Local Memory, pitch 33),
// synchronizes, and writes back coalesced along output axis M. Native 3D
// dispatch maps (batch, row_tile, col_tile) directly to work-group axes with
// linear 0/1-dim batch offsets (zero IntDivider overhead).
template <typename scalar_t, typename out_t, typename acc_t, typename ops_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<3>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (syclexp::sub_group_size<kReduceSubGroupSize>))
void outer_transposed_slm_reduce_kernel(
    TransposeReduceLayout layout,
    const scalar_t* input,
    out_t* output,
    const ops_t ops,
    acc_t ident) {
  const auto item = syclext::this_work_item::get_nd_item<3>();
  auto* tile = static_cast<acc_t*>(syclexp::get_work_group_scratch_memory());
  const auto sg = item.get_sub_group();
  const uint32_t num_subgroups = sg.get_group_linear_range();
  const uint32_t local_row = sg.get_group_linear_id();
  const uint32_t local_col = sg.get_local_linear_id();

  const uint32_t batch_id = item.get_group(0);
  const uint32_t row_tile = item.get_group(1);
  const uint32_t col_tile = item.get_group(2);
  uint32_t batch_in = 0;
  uint32_t batch_out = 0;
  if (layout.linear_batch) {
    batch_in = batch_id * layout.in_batch_stride;
    batch_out = batch_id * layout.out_batch_stride;
  } else {
    auto bo = layout.batch_offsets.get(batch_id);
    batch_in = bo[0];
    batch_out = bo[1];
  }

  const uint32_t row_base = row_tile * kTransposeTileM;
  const uint32_t col_base = col_tile * kTransposeTileK;

  // Stage 1: coalesced loads along K, serial reduction along R, store to SLM.
  const uint32_t col = col_base + local_col;
  if (col < layout.cols) {
    const uint32_t row_end = row_base + kTransposeTileM < layout.rows
        ? (row_base + kTransposeTileM)
        : layout.rows;
    for (uint32_t global_row = row_base + local_row; global_row < row_end;
         global_row += num_subgroups) {
      const auto* src =
          input + batch_in + global_row * layout.in_row_stride + col;
      acc_t val = ident;
      for (uint32_t r = 0; r < layout.reduction; ++r) {
        val = ops.reduce(val, c10::load(src + r * layout.in_reduce_stride), r);
      }
      tile[(global_row - row_base) * kTransposeSlmPitch + local_col] = val;
    }
  }
  sycl::group_barrier(item.get_group());

  // Stage 2: swap local axes so adjacent lanes write contiguous output along M.
  if (row_base + local_col < layout.rows) {
    auto* dst = output + batch_out + row_base + local_col;
    const uint32_t col_end = col_base + kTransposeTileK < layout.cols
        ? (col_base + kTransposeTileK)
        : layout.cols;
    for (uint32_t global_col = col_base + local_row; global_col < col_end;
         global_col += num_subgroups) {
      dst[global_col * layout.out_col_stride] = ops.project(
          tile[local_col * kTransposeSlmPitch + (global_col - col_base)]);
    }
  }
}

template <typename scalar_t, typename out_t, typename acc_t, typename ops_t>
inline void launch_specialized_reduction(
    const at::TensorIterator& iter,
    const ReductionProblem& prob,
    ReductionSchedule schedule,
    const ReductionKernelConfig& cfg,
    const ops_t& ops,
    acc_t ident) {
  const auto* in_ptr = static_cast<const scalar_t*>(iter.data_ptr(1));
  auto* out_ptr = static_cast<out_t*>(iter.data_ptr(0));
  const size_t global_items =
      static_cast<size_t>(cfg.num_groups) * static_cast<size_t>(cfg.wg_size);
  const size_t local_items = static_cast<size_t>(cfg.wg_size);

  switch (schedule) {
    case ReductionSchedule::InnerRowSLM: {
      const InnerSlmReduceLayout layout{
          static_cast<uint32_t>(prob.M),
          static_cast<uint32_t>(prob.R),
          static_cast<uint32_t>(prob.output_stride_m),
          cfg.slm_stride_elems,
          cfg.slm_swizzle_mask,
          make_m_out_offset_calculator(prob)};
      sycl_kernel_submit<
          inner_row_slm_reduce_kernel<scalar_t, out_t, acc_t, ops_t>>(
          sycl::range<1>{global_items},
          sycl::range<1>{local_items},
          getCurrentXPUStream(),
          cfg.slm_bytes,
          layout,
          in_ptr,
          out_ptr,
          ops,
          ident);
      return;
    }

    case ReductionSchedule::InnerRowSubgroup: {
      const bool linear_only =
          (prob.num_batch_dims == 0 && prob.m_out_dims_count == 0);
      if (linear_only) {
        const InnerSgLinearLayout layout{
            static_cast<uint32_t>(prob.num_outputs),
            static_cast<uint32_t>(prob.R),
            cfg.rows_per_group,
            static_cast<uint32_t>(prob.input_stride_m),
            static_cast<uint32_t>(prob.output_stride_m)};
        sycl_kernel_submit<
            inner_row_sg_linear_reduce_kernel<scalar_t, out_t, acc_t, ops_t>>(
            sycl::range<1>{global_items},
            sycl::range<1>{local_items},
            getCurrentXPUStream(),
            0,
            layout,
            in_ptr,
            out_ptr,
            ops,
            ident);
      } else {
        const bool has_batch = (prob.num_batch_dims > 0);
        const InnerSgStridedLayout layout{
            static_cast<uint32_t>(prob.num_outputs),
            static_cast<uint32_t>(prob.R),
            cfg.rows_per_group,
            static_cast<uint32_t>(prob.input_stride_m),
            static_cast<uint32_t>(prob.output_stride_m),
            at::detail::IntDivider<uint32_t>(
                std::max<uint32_t>(1u, static_cast<uint32_t>(prob.M))),
            has_batch ? make_batch_offset_calculator(prob, 1)
                      : make_m_out_offset_calculator_2(prob),
            has_batch};
        sycl_kernel_submit<
            inner_row_sg_strided_reduce_kernel<scalar_t, out_t, acc_t, ops_t>>(
            sycl::range<1>{global_items},
            sycl::range<1>{local_items},
            getCurrentXPUStream(),
            0,
            layout,
            in_ptr,
            out_ptr,
            ops,
            ident);
      }
      return;
    }

    case ReductionSchedule::OuterAlignedV1: {
      const uint32_t k_vecs = static_cast<uint32_t>(prob.K);
      const OuterAlignedReduceLayout layout{
          static_cast<uint32_t>(prob.num_outputs),
          static_cast<uint32_t>(prob.M),
          static_cast<uint32_t>(prob.R),
          static_cast<uint32_t>(prob.input_stride_r),
          static_cast<uint32_t>(prob.input_stride_m),
          static_cast<uint32_t>(prob.output_stride_m),
          at::detail::IntDivider<uint32_t>(std::max<uint32_t>(1u, k_vecs)),
          at::detail::IntDivider<uint32_t>(
              std::max<uint32_t>(1u, static_cast<uint32_t>(prob.M))),
          make_batch_offset_calculator(prob, 1)};
      sycl_kernel_submit<
          outer_aligned_reduce_kernel<1, scalar_t, out_t, acc_t, ops_t>>(
          sycl::range<1>{global_items},
          sycl::range<1>{local_items},
          getCurrentXPUStream(),
          0,
          layout,
          in_ptr,
          out_ptr,
          ops,
          ident);
      return;
    }

    case ReductionSchedule::OuterAlignedV4: {
      const uint32_t k_vecs = static_cast<uint32_t>(prob.K / 4);
      const OuterAlignedReduceLayout layout{
          static_cast<uint32_t>(prob.num_outputs / 4),
          static_cast<uint32_t>(prob.M),
          static_cast<uint32_t>(prob.R),
          static_cast<uint32_t>(prob.input_stride_r / 4),
          static_cast<uint32_t>(prob.input_stride_m / 4),
          static_cast<uint32_t>(prob.output_stride_m / 4),
          at::detail::IntDivider<uint32_t>(std::max<uint32_t>(1u, k_vecs)),
          at::detail::IntDivider<uint32_t>(
              std::max<uint32_t>(1u, static_cast<uint32_t>(prob.M))),
          make_batch_offset_calculator(prob, 4)};
      sycl_kernel_submit<
          outer_aligned_reduce_kernel<4, scalar_t, out_t, acc_t, ops_t>>(
          sycl::range<1>{global_items},
          sycl::range<1>{local_items},
          getCurrentXPUStream(),
          0,
          layout,
          in_ptr,
          out_ptr,
          ops,
          ident);
      return;
    }

    case ReductionSchedule::OuterTransposedSLM: {
      const bool linear_batch = (prob.num_batch_dims <= 1);
      const uint32_t in_bs = (prob.num_batch_dims == 1)
          ? static_cast<uint32_t>(prob.batch_dims[0].in_stride)
          : 0u;
      const uint32_t out_bs = (prob.num_batch_dims == 1)
          ? static_cast<uint32_t>(prob.batch_dims[0].out_stride)
          : 0u;
      const TransposeReduceLayout layout{
          static_cast<uint32_t>(prob.M),
          static_cast<uint32_t>(prob.K),
          static_cast<uint32_t>(prob.R),
          static_cast<uint32_t>(prob.input_stride_m),
          static_cast<uint32_t>(prob.input_stride_r),
          static_cast<uint32_t>(prob.output_stride_k),
          in_bs,
          out_bs,
          linear_batch,
          linear_batch ? OffsetCalculator<2, uint32_t>(0, nullptr, nullptr)
                       : make_batch_offset_calculator(prob, 1)};
      sycl_kernel_submit<
          outer_transposed_slm_reduce_kernel<scalar_t, out_t, acc_t, ops_t>>(
          sycl::range<3>{
              static_cast<size_t>(prob.num_batches),
              static_cast<size_t>(cfg.row_tiles),
              static_cast<size_t>(cfg.col_tiles) * local_items},
          sycl::range<3>{1, 1, local_items},
          getCurrentXPUStream(),
          cfg.slm_bytes,
          layout,
          in_ptr,
          out_ptr,
          ops,
          ident);
      return;
    }

    case ReductionSchedule::Generic:
      return;
  }
}

} // namespace detail

using namespace detail;
using at::detail::Array;

inline int64_t div_up(int64_t a, int64_t b) {
  return (a + b - 1) / b;
}

// returns floor(log2(n))
inline int last_pow2(int n) {
  n |= (n >> 1);
  n |= (n >> 2);
  n |= (n >> 4);
  n |= (n >> 8);
  n |= (n >> 16);
  return std::max(1, n - (n >> 1));
}

static void reduce_fraction(size_t& numerator, size_t& denominator) {
#ifdef _MSC_VER
  // MSVC's std::gcd does runtime ISA dispatch through a global variable and
  // CPU builtins, which cannot be used in device code; use Euclid's algorithm.
  size_t gcd = denominator;
  size_t b = numerator;
  while (b != 0) {
    gcd %= b;
    std::swap(gcd, b);
  }
#else
  auto gcd = std::gcd(numerator, denominator);
#endif
  numerator /= gcd;
  denominator /= gcd;
}

struct ReduceConfig {
  static constexpr int GROUP_X = 0;
  static constexpr int GROUP_Y = 1;
  static constexpr int GROUP = 2;

  ReduceConfig(int element_size_bytes, int num_outputs, int num_inputs)
      : element_size_bytes(element_size_bytes),
        num_inputs(num_inputs),
        num_outputs(num_outputs) {}

  int element_size_bytes;
  int num_inputs;
  int num_outputs;
  int step_input = 1;
  int step_output = 1;
  int groups_per_output = 1;
  int input_mult[3] = {0, 0, 0};
  int output_mult[2] = {0, 0};

  // Change terms in accordance with SYCL
  // Common pattern: width is equal to sub-group size
  int group_width;
  int group_height;
  int num_items; /* workgroup size */

  bool vectorize_input = false;
  int input_vec_size = 1;
  int output_vec_size = 1;
  // Store a work-item's output_vec_size outputs as one explicitly built
  // vector. Separate stores of 1/2-byte outputs leave dwords partially written
  // in each store message, which runs several times slower on some platforms,
  // and output_vec_size depends on the iterator layout, so the compiler cannot
  // be relied on to vectorize the writes. Set on the host only when the outputs
  // are dense and vector-aligned (can_vectorize_output_store).
  bool explicit_vectorize_output = false;

  template <typename T, auto* K>
  void set_group_dimension(int64_t dim0, int64_t dim1) {
    int64_t max_wg_sz = at::xpu::getKernelMaxWorkGroupSize<K>();
    // Bypass reduction on SLM by sparing workload to other SGs. As the
    // result, reduction of small shape input only requires some shift
    // operations in side of SG. It is functional WA. We got case failures on
    // some platforms supporting SIMD8.
    // https://github.com/intel/torch-xpu-ops/issues/698
    int64_t max_sg_sz = at::xpu::getDeviceMinSubGroupSize() == 8
        ? at::xpu::getDeviceMinSubGroupSize()
        : at::xpu::getDeviceMaxSubGroupSize();
    // Tree reductions in group_x/y_reduce halve the dimension, so every group
    // dimension must be a power of two; the per-kernel max work-group size is
    // not (e.g. 768 for ArgMin on PTL).
    const int max_num_items = last_pow2(max_wg_sz / output_vec_size);
    int dim0_pow2 = dim0 < max_num_items ? static_cast<int>(last_pow2(dim0))
                                         : max_num_items;
    int dim1_pow2 = dim1 < max_num_items ? static_cast<int>(last_pow2(dim1))
                                         : max_num_items;
    group_width = std::min(dim0_pow2, int(max_sg_sz));
    group_height = std::min(dim1_pow2, int(max_num_items / group_width));
    group_width = std::min(dim0_pow2, int(max_num_items / group_height));
    num_items = group_width * group_height;

    if (num_items < max_sg_sz) {
      // Hardware always allocates full sub-group regardless of work-group size.
      // Enforce group_width to align with sub-group size.
      group_width = max_sg_sz;
      // Ensure num_items <= max_num_items
      group_height = std::min(group_height, max_num_items / group_width);
      num_items = group_width * group_height;
    }
  }

  int split_input(int parallelism) {
    int step = step_input;
    step_input *= parallelism;
    return step;
  }

  int split_output(int parallelism) {
    int step = step_output;
    step_output *= parallelism;
    return step;
  }

  // Becareful of the geometry order
  sycl::range<2> group_sz() const {
    return {(size_t)group_height, (size_t)group_width};
  }
  sycl::range<2> global_sz() const {
    return {
        (size_t)(groups_per_output * group_height),
        (size_t)(group_width *
                 div_up(num_outputs / output_vec_size, step_output))};
  }
  sycl::range<2> n_groups() const {
    return {
        (size_t)(groups_per_output),
        (size_t)(div_up(num_outputs / output_vec_size, step_output))};
  }

  bool should_group_x_reduce() const {
    return input_mult[GROUP_X] != 0;
  }

  bool should_group_y_reduce() const {
    return input_mult[GROUP_Y] != 0;
  }

  bool should_global_reduce() const {
    return input_mult[GROUP] != 0;
  }

  bool should_store(sycl::nd_item<2> pos, int output_idx) const {
    return output_idx < num_outputs &&
        (!should_group_x_reduce() || pos.get_local_id(1) == 0) &&
        (!should_group_y_reduce() || pos.get_local_id(0) == 0);
  }

  bool should_reduce_tail(sycl::nd_item<2> pos) const {
    return (!should_group_y_reduce() || pos.get_local_id(0) == 0) &&
        (!should_global_reduce() || pos.get_group(0) == 0);
  }

  int input_idx(sycl::nd_item<2> pos) const {
    int lane = pos.get_local_id(1);
    int thread = pos.get_local_id(0);
    int group_y = pos.get_group(0);
    return (
        lane * input_mult[GROUP_X] + thread * input_mult[GROUP_Y] +
        group_y * input_mult[GROUP]);
  }

  template <int output_vec_size>
  int output_idx(sycl::nd_item<2> pos) const {
    int lane = pos.get_local_id(1);
    int thread = pos.get_local_id(0);
    int group_x = pos.get_group(1);
    return (lane * output_mult[GROUP_X] + thread * output_mult[GROUP_Y] +
            group_x * step_output) *
        output_vec_size;
  }

  int slm_offset(sycl::nd_item<2> pos, int offset) const {
    return pos.get_local_id(1) +
        (pos.get_local_id(0) + offset) * pos.get_local_range(1);
  }

  int staging_memory_offset(sycl::nd_item<2> pos, int wg_y) const {
    int offset = wg_y + pos.get_group(1) * pos.get_group_range(0);
    if (!should_group_x_reduce()) {
      offset = pos.get_local_id(1) + offset * pos.get_local_range(1);
    }
    return offset;
  }

  int slm_sz() const {
    // if (!should_group_y_reduce() && (!should_group_x_reduce() ||
    // group_width
    // <= 32)) { return 0; }
    return element_size_bytes * num_items * output_vec_size;
  }

  int64_t global_memory_size() const {
    if (!should_global_reduce()) {
      return 0;
    }
    auto size = (int64_t)element_size_bytes * num_outputs * groups_per_output;
    if (!should_group_x_reduce()) {
      size *= group_sz()[1] * output_vec_size;
    }
    return size;
  }

  int semaphore_size() const {
    if (!should_global_reduce()) {
      return 0;
    }
    return sizeof(int) * n_groups()[1];
  }

  int values_per_item() const {
    return div_up(num_inputs, step_input);
  }
};

std::ostream& operator<<(std::ostream& out, const ReduceConfig& config);

template <int output_vec_size, typename R>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<2>))
void reduce_kernel(R reduction) {
  reduction.template run<output_vec_size>();
}

template <typename index_t>
static OffsetCalculator<2, index_t> make_output_calculator(
    const at::TensorIterator& iter) {
  int num_reduce_dims = iter.num_reduce_dims();
  int num_output_dims = iter.ndim() - num_reduce_dims;
  int input_index = iter.ntensors() - 1;
  int output_index = 0;
  std::array<const int64_t*, 2> strides = {
      iter.strides(output_index).data() + num_reduce_dims,
      iter.strides(input_index).data() + num_reduce_dims,
  };
  auto shape = iter.shape().data() + num_reduce_dims;
  return OffsetCalculator<2, index_t>(num_output_dims, shape, strides.data());
}

template <typename index_t>
static OffsetCalculator<1, index_t> make_input_calculator(
    const at::TensorIterator& iter) {
  int num_reduce_dims = iter.num_reduce_dims();
  int input_index = iter.ntensors() - 1;
  std::array<const int64_t*, 1> strides = {
      iter.strides(input_index).data(),
  };
  return OffsetCalculator<1, index_t>(
      num_reduce_dims, iter.shape().data(), strides.data());
}

template <typename out_scalar_t, typename func_t>
struct func_wrapper_t {
  using arg_t = typename binary_function_traits<func_t>::arg1_t;
  using scalar_t = typename binary_function_traits<func_t>::arg2_t;
  // Propagate native_sycl_op from func_t
  using native_sycl_op = native_sycl_op_t<func_t>;

  func_t combine;
  static inline out_scalar_t project(arg_t arg) {
    return (out_scalar_t)arg;
  }

  static inline arg_t translate_idx(arg_t acc, int64_t /*idx*/) {
    return acc;
  }

  func_wrapper_t(const func_t& op) : combine(op) {}

  arg_t reduce(arg_t acc, scalar_t val, int64_t idx) const {
    return combine(acc, val);
  }
};

template <typename out_scalar_t, typename func_t>
func_wrapper_t<out_scalar_t, func_t> func_wrapper(const func_t& op) {
  return func_wrapper_t<out_scalar_t, func_t>{op};
}

// Optional constexpr bool ops_t::single_accumulator defaults to false. When
// true, each work-item shares one accumulator per output across vector/unrolled
// elements; this must preserve the op's semantics. reduce() receives strictly
// increasing indices per accumulator; combine() must handle unordered partials.
template <typename ops_t, typename = void>
struct single_accumulator : std::false_type {};

template <typename ops_t>
struct single_accumulator<
    ops_t,
    std::void_t<decltype(ops_t::single_accumulator)>>
    : std::bool_constant<ops_t::single_accumulator> {};

template <
    typename scalar_t,
    typename ops_t,
    typename index_t,
    typename out_scalar_t = scalar_t,
    int vt0 = 4>
struct ReduceOp {
  using traits = function_traits<decltype(&ops_t::reduce)>;
  using arg_t = std::decay_t<typename traits::template arg<0>::type>;

  using InputCalculator = OffsetCalculator<1, index_t>;
  using OutputCalculator = OffsetCalculator<2, index_t>;

  using arg1_t =
      typename binary_function_traits<decltype(&ops_t::combine)>::arg1_t;
  using arg2_t =
      typename binary_function_traits<decltype(&ops_t::combine)>::arg2_t;

  static constexpr bool can_accumulate_in_output =
      std::is_convertible_v<arg_t, out_scalar_t> &&
      std::is_convertible_v<out_scalar_t, arg_t>;

  static constexpr bool use_single_accumulator =
      single_accumulator<ops_t>::value;

  static constexpr float acc_buffer_multiplier =
      (float)sizeof(arg_t) / sizeof(out_scalar_t);

  ops_t ops;
  arg_t ident;
  ReduceConfig config;
  InputCalculator input_calc;
  OutputCalculator output_calc;
  const void* src;
  const char* dst[2]; // it accepts at most two destinations
  // acc_buf used for accumulation among sub Tensor Iterator when accumulation
  // on output is not permissible
  void* acc_buf;
  // workgroup buf used for accumulation between workgrouops during global
  // reduction
  void* group_buf;
  int* semaphores;
  int64_t base_idx;
  bool accumulate;
  bool final_output;
  int noutputs;

  ReduceOp(
      ops_t ops,
      ReduceConfig config,
      InputCalculator input_calc,
      OutputCalculator output_calc,
      const void* src,
      char* dst0,
      std::optional<char*> dst1,
      void* acc_buf,
      void* group_buf,
      int* semaphores,
      arg_t ident,
      int noutputs,
      int64_t base_idx)
      : ops(ops),
        ident(ident),
        config(config),
        input_calc(input_calc),
        output_calc(output_calc),
        src(src),
        acc_buf(acc_buf),
        group_buf(group_buf),
        semaphores(semaphores),
        base_idx(base_idx),
        noutputs(noutputs) {
    dst[0] = dst0;
    if (dst1.has_value()) {
      dst[1] = dst1.value();
    }
  }

  template <int output_vec_size>
  void run() const {
    auto pos = syclext::this_work_item::get_nd_item<2>();
    char* shared = static_cast<char*>(syclexp::get_work_group_scratch_memory());
    index_t output_idx = config.output_idx<output_vec_size>(pos);
    index_t input_idx = config.input_idx(pos);
    auto base_offsets1 = output_calc.get(output_idx)[1];

    using arg_vec_t = at::detail::Array<arg_t, output_vec_size>;
    arg_vec_t value;
#pragma unroll(output_vec_size)
    for (int i = 0; i < output_vec_size; i++) {
      value[i] = ident;
    }

    if (output_idx < (index_t)config.num_outputs &&
        input_idx < (index_t)config.num_inputs) {
      const scalar_t* input_slice =
          (const scalar_t*)((const char*)src + base_offsets1);
      value = item_reduce<output_vec_size>(pos, input_slice);
    }

    auto combine = [this](arg1_t value, arg2_t other) -> arg1_t {
      return ops.combine(value, other);
    };

    using native_op_t = native_sycl_op_t<ops_t>;

    if (config.should_group_x_reduce() && config.should_group_y_reduce()) {
      value = group_reduce<
          arg_t,
          decltype(pos),
          decltype(combine),
          native_op_t,
          output_vec_size>(
          pos, config.num_items, shared, value, combine, ident);
    } else {
      if (config.should_group_y_reduce()) {
        value = group_y_reduce<
            arg_t,
            decltype(pos),
            decltype(combine),
            output_vec_size>(pos, shared, value, combine);
      }
      if (config.should_group_x_reduce()) {
        value = group_x_reduce<
            arg_t,
            decltype(pos),
            decltype(combine),
            output_vec_size>(pos, shared, value, combine);
      }
    }

    using out_ptr_vec_t = at::detail::Array<out_scalar_t*, output_vec_size>;
    using offset_vec_t = at::detail::Array<index_t, output_vec_size>;
    offset_vec_t base_offsets;
    out_ptr_vec_t out;

#pragma unroll
    for (int i = 0; i < output_vec_size; i++) {
      base_offsets[i] = output_calc.get(output_idx + i)[0];
      out[i] = (out_scalar_t*)((char*)dst[0] + base_offsets[i]);
    }

    arg_vec_t* acc = nullptr;
    if (acc_buf != nullptr) {
      size_t numerator = sizeof(arg_t);
      size_t denominator = sizeof(out_scalar_t);
      reduce_fraction(numerator, denominator);
      acc = (arg_vec_t*)((char*)acc_buf +
                         (base_offsets[0] * numerator / denominator));
    }

    if (config.should_global_reduce()) {
      value = global_reduce<output_vec_size>(pos, value, acc, shared);
    } else if (config.should_store(pos, output_idx)) {
      if (accumulate) {
#pragma unroll
        for (int i = 0; i < output_vec_size; i++) {
          value[i] = ops.translate_idx(value[i], base_idx);
        }
      }

      if (acc == nullptr) {
        if (accumulate) {
          value =
              accumulate_in_output<output_vec_size, can_accumulate_in_output>(
                  out, value);
        }
        if (final_output) {
          set_results_to_output<output_vec_size>(value, base_offsets);
        } else {
#pragma unroll
          for (int i = 0; i < output_vec_size; i++) {
            *(out[i]) = get_accumulated_output<can_accumulate_in_output>(
                out[i], value[i]);
          }
        }
      } else {
        if (accumulate) {
#pragma unroll
          for (int i = 0; i < output_vec_size; i++) {
            value[i] = ops.combine((*acc)[i], value[i]);
          }
        }
        if (final_output) {
          set_results_to_output<output_vec_size>(value, base_offsets);
        } else {
          *acc = value;
        }
      }
    }
  }

  template <int output_vec_size>
  at::detail::Array<arg_t, output_vec_size> item_reduce(
      sycl::nd_item<2> pos,
      const scalar_t* data) const {
    if (config.vectorize_input) {
      // assert(output_vec_size == 1);
      // reduce at the header of input_slice where memory is not aligned,
      // so that group_reduce will have an aligned memory to work on.
      switch (config.input_vec_size) {
        case 16:
          return {input_vectorized_item_reduce_impl<16>(pos, data)};
        case 8:
          return {input_vectorized_item_reduce_impl<8>(pos, data)};
        case 4:
          return {input_vectorized_item_reduce_impl<4>(pos, data)};
        case 2:
          return {input_vectorized_item_reduce_impl<2>(pos, data)};
        default:
          return {input_vectorized_item_reduce_impl<1>(pos, data)};
      };
    } else {
      index_t element_stride = input_calc.strides_[0][0] / sizeof(scalar_t);
      bool is_contiguous = (input_calc.dims == 1 && element_stride == 1);
      if (is_contiguous) {
        return item_reduce_impl<output_vec_size>(
            pos, data, [](index_t idx) { return idx; });
      } else if (input_calc.dims == 1) {
        return item_reduce_impl<output_vec_size>(
            pos, data, [&](index_t idx) { return idx * element_stride; });
      } else {
        return item_reduce_impl<output_vec_size>(pos, data, [&](index_t idx) {
          return input_calc.get(idx)[0] / sizeof(scalar_t);
        });
      }
    }
  }

  template <int input_vec_size>
  arg_t input_vectorized_item_reduce_impl(
      sycl::nd_item<2> pos,
      const scalar_t* data) const {
    // Keep reduce() indices strictly increasing per accumulator through the
    // head, vectorized body, and tail; index-free min/max relies on this.
    index_t end = config.num_inputs;
    // Handle the head of input slice where data is not aligned
    arg_t value = ident;
    // sycl provided the composition so we don't need to rewrite it.
    constexpr int align_bytes =
        alignof(at::native::memory::aligned_vector<scalar_t, input_vec_size>);
    constexpr int align_elements = align_bytes / sizeof(scalar_t);
    int shift = ((uint64_t)data) % align_bytes / sizeof(scalar_t);
    if (shift > 0) {
      int idx = pos.get_local_id(1);
      if (idx >= shift && idx < align_elements &&
          config.should_reduce_tail(pos)) {
        value = ops.reduce(
            value,
            c10::load(data + pos.get_local_id(1) - shift),
            pos.get_local_id(1) - shift);
      }
      // align data to vector start
      data += align_elements - shift;
      if (end > (index_t)align_elements - shift)
        end -= align_elements - shift; /* warning: end flip */
      else
        end = 0;
      shift = align_elements - shift;
    }

    index_t idx = config.input_idx(pos);
    const index_t stride = config.step_input;

    // multiple registers
    constexpr int num_accumulators =
        use_single_accumulator ? 1 : input_vec_size;
    arg_t value_list[num_accumulators];
    value_list[0] = value;

#pragma unroll
    for (int i = 1; i < num_accumulators; ++i) {
      value_list[i] = ident;
    }

    while (idx * input_vec_size + input_vec_size - 1 < end) {
      const auto values_vec = memory::load_vector<input_vec_size>(data, idx);
#pragma unroll
      for (index_t i = 0; i < input_vec_size; ++i) {
        auto& acc = value_list[use_single_accumulator ? 0 : i];
        acc = ops.reduce(acc, values_vec[i], shift + idx * input_vec_size + i);
      }
      idx += stride;
    }

    // tail
    index_t tail_start = end - end % input_vec_size;
    if (config.should_reduce_tail(pos)) {
      int idx = tail_start + pos.get_local_id(1);
      if ((index_t)idx < end) {
        const auto value = c10::load(data + idx);
        value_list[0] = ops.reduce(value_list[0], value, idx + shift);
      }
    }

    // registers accumulation
#pragma unroll
    for (int i = 1; i < num_accumulators; ++i) {
      value_list[0] = ops.combine(value_list[0], value_list[i]);
    }
    return value_list[0];
  }

  template <int output_vec_size, typename offset_calc_t>
  at::detail::Array<arg_t, output_vec_size> item_reduce_impl(
      sycl::nd_item<2> pos,
      const scalar_t* data_,
      offset_calc_t calc) const {
    // Keep reduce() indices strictly increasing per accumulator through the
    // unrolled body and tail; index-free min/max relies on this.
    index_t idx = config.input_idx(pos);
    const index_t end = config.num_inputs;
    const index_t stride = config.step_input;

    using arg_vec_t = at::detail::Array<arg_t, output_vec_size>;
    using load_t =
        at::native::memory::aligned_vector<scalar_t, output_vec_size>;

    constexpr int num_accumulators = use_single_accumulator ? 1 : vt0;
    arg_vec_t value_list[num_accumulators];

#pragma unroll
    for (int i = 0; i < num_accumulators; i++) {
#pragma unroll(output_vec_size)
      for (int j = 0; j < output_vec_size; ++j) {
        value_list[i][j] = ident;
      }
    }

    load_t values[vt0];

    while (idx + (vt0 - 1) * stride < end) {
#pragma unroll(vt0)
      for (index_t i = 0; i < vt0; ++i) {
        const auto offset = calc(idx + i * stride) / output_vec_size;
        values[i] = memory::load_vector<output_vec_size>(data_, offset);
      }
#pragma unroll(vt0)
      for (index_t i = 0; i < vt0; ++i) {
#pragma unroll(output_vec_size)
        for (index_t j = 0; j < output_vec_size; ++j) {
          auto& acc = value_list[use_single_accumulator ? 0 : i][j];
          acc = ops.reduce(acc, values[i][j], idx + i * stride);
        }
      }
      idx += stride * vt0;
    }

    // tail
    int idx_ = idx;
#pragma unroll(vt0)
    for (index_t i = 0; i < vt0; ++i) {
      if (idx >= end) {
        break;
      }
      const auto offset = calc(idx) / output_vec_size;
      values[i] = memory::load_vector<output_vec_size>(data_, offset);
      idx += stride;
    }
    idx = idx_;
#pragma unroll(vt0)
    for (index_t i = 0; i < vt0; ++i) {
      if (idx >= end) {
        break;
      }
#pragma unroll(output_vec_size)
      for (index_t j = 0; j < output_vec_size; ++j) {
        auto& acc = value_list[use_single_accumulator ? 0 : i][j];
        acc = ops.reduce(acc, values[i][j], idx);
      }
      idx += stride;
    }

    // combine accumulators
#pragma unroll
    for (int i = 1; i < num_accumulators; ++i) {
#pragma unroll(output_vec_size)
      for (index_t j = 0; j < output_vec_size; ++j) {
        value_list[0][j] = ops.combine(value_list[0][j], value_list[i][j]);
      }
    }
    return value_list[0];
  }

  // In/out from slm pointers
  bool mark_group_finished(sycl::nd_item<2> pos) const {
    syclexp::work_group_static<bool> finished;
    sycl::atomic_fence(sycl_mem_odr_rel, sycl_mem_scp_dev);
    sycl::group_barrier(pos.get_group());

    if (pos.get_local_linear_id() == 0) {
      sycl_atomic_ref_rlx_dev_global_t<int> count(semaphores[pos.get_group(1)]);
      int prev_groups_finished = count.fetch_add(
          1, sycl_mem_odr_acq_rel
          /* , default memory scope is device */);
      finished = (prev_groups_finished == (int)(pos.get_group_range(0) - 1));
    }
    sycl::group_barrier(pos.get_group());
    return finished;
  }

  template <int output_vec_size, bool can_acc>
    requires can_acc
  at::detail::Array<arg_t, output_vec_size> accumulate_in_output(
      at::detail::Array<out_scalar_t*, output_vec_size> out,
      at::detail::Array<arg_t, output_vec_size> value) const {
    at::detail::Array<arg_t, output_vec_size> ret;
#pragma unroll(output_vec_size)
    for (int i = 0; i < output_vec_size; ++i) {
      ret[i] = ops.combine(*(out[i]), value[i]);
    }
    return ret;
  }

  template <bool can_acc>
    requires can_acc
  out_scalar_t get_accumulated_output(out_scalar_t* out, arg_t value) const {
    assert(!final_output);
    return (out_scalar_t)value;
  }

  // This function should never be called --
  // It's the version of `accumulate_in_output`
  // when accumulation in the output is not possible.
  template <int output_vec_size, bool can_acc>
    requires(!can_acc)
  at::detail::Array<arg_t, output_vec_size> accumulate_in_output(
      at::detail::Array<out_scalar_t*, output_vec_size>,
      at::detail::Array<arg_t, output_vec_size>) const {
    assert(false);
    return arg_t{};
  }

  // This function should never be called --
  // it's the version of `get_accumulated_output`
  // when accumulation in the output is not possible.
  template <bool can_acc>
    requires(!can_acc)
  out_scalar_t get_accumulated_output(out_scalar_t* out, arg_t value) const {
    assert(false);
    return *out;
  }

  template <class T>
  void set_results(const T x, const index_t base_offset) const {
    assert(noutputs == 1);
    auto res = (out_scalar_t*)((char*)dst[0] + base_offset);
    *res = x;
  }

  // Currently implemented for max of two outputs
  template <class T1, class T2>
  void set_results(const at::xpu::pair<T1, T2> x, const index_t base_offset)
      const {
    if (noutputs >= 1) {
      auto res0 = (T1*)((char*)dst[0] + base_offset);
      *res0 = x.first;
    }
    if (noutputs >= 2) {
      // base offset is computed assuming element size being sizeof(T1), so we
      // need to make a correction to obtain the correct base offset
      auto res1 = (T2*)((char*)dst[1] + base_offset / sizeof(T1) * sizeof(T2));
      *res1 = x.second;
    }
  }

  template <int output_vec_size>
  void set_results_to_output(
      at::detail::Array<arg_t, output_vec_size> value,
      at::detail::Array<index_t, output_vec_size> base_offset) const {
    assert(final_output);
    using res_t = std::decay_t<decltype(ops.project(value[0]))>;
    if constexpr (output_vec_size > 1 && !is_xpu_pair_v<res_t>) {
      if (config.explicit_vectorize_output) {
        using vec_t = memory::aligned_vector<out_scalar_t, output_vec_size>;
        vec_t v;
#pragma unroll(output_vec_size)
        for (int i = 0; i < output_vec_size; ++i) {
          v.val[i] = ops.project(value[i]);
        }
        *reinterpret_cast<vec_t*>((char*)dst[0] + base_offset[0]) = v;
        return;
      }
    }
#pragma unroll(output_vec_size)
    for (int i = 0; i < output_vec_size; ++i) {
      set_results(ops.project(value[i]), base_offset[i]);
    }
  }

  template <int output_vec_size>
  at::detail::Array<arg_t, output_vec_size> global_reduce(
      sycl::nd_item<2> pos,
      at::detail::Array<arg_t, output_vec_size> value,
      at::detail::Array<arg_t, output_vec_size>* acc,
      char* shared_memory) const {
    using arg_vec_t = at::detail::Array<arg_t, output_vec_size>;
    using out_ptr_vec_t = at::detail::Array<out_scalar_t*, output_vec_size>;
    using offset_vec_t = at::detail::Array<index_t, output_vec_size>;

    arg_vec_t* reduce_buffer = (arg_vec_t*)group_buf;
    index_t output_idx = config.output_idx<output_vec_size>(pos);
    offset_vec_t base_offsets;
    out_ptr_vec_t out;

#pragma unroll(output_vec_size)
    for (int i = 0; i < output_vec_size; ++i) {
      base_offsets[i] = output_calc.get(output_idx + i)[0];
      out[i] = (out_scalar_t*)((char*)dst[0] + base_offsets[i]);
    }

    bool should_store = config.should_store(pos, output_idx);
    if (should_store) {
      index_t offset = config.staging_memory_offset(pos, pos.get_group(0));
      reduce_buffer[offset] = value;
    }

    bool is_last_group_done = mark_group_finished(pos);

    if (is_last_group_done) {
      sycl::atomic_fence(sycl_mem_odr_acq, sycl_mem_scp_dev);
      value = ident;
      if (config.should_group_x_reduce()) {
        index_t input_offset =
            pos.get_local_id(1) + pos.get_local_id(0) * pos.get_local_range(1);
        index_t step = pos.get_local_range(0) * pos.get_local_range(1);
        for (; input_offset < (index_t)config.groups_per_output;
             input_offset += step) {
          index_t idx = config.staging_memory_offset(pos, input_offset);
          arg_vec_t next = reduce_buffer[idx];
#pragma unroll(output_vec_size)
          for (int i = 0; i < output_vec_size; ++i) {
            value[i] = ops.combine(value[i], next[i]);
          }
        }
      } else {
        index_t input_offset = pos.get_local_id(0);
        index_t step = pos.get_local_range(0);
        for (; input_offset < (index_t)config.groups_per_output;
             input_offset += step) {
          index_t idx = config.staging_memory_offset(pos, input_offset);
          arg_vec_t next = reduce_buffer[idx];
#pragma unroll(output_vec_size)
          for (int i = 0; i < output_vec_size; ++i) {
            value[i] = ops.combine(value[i], next[i]);
          }
        }
      }

      auto combine = [this](arg1_t value, arg2_t other) -> arg1_t {
        return ops.combine(value, other);
      };

      value = group_y_reduce<
          arg_t,
          decltype(pos),
          decltype(combine),
          output_vec_size>(pos, shared_memory, value, combine);
      if (config.should_group_x_reduce()) {
        value = group_x_reduce<
            arg_t,
            decltype(pos),
            decltype(combine),
            output_vec_size>(pos, shared_memory, value, combine);
      }
      if (should_store) {
        if (accumulate) {
#pragma unroll(output_vec_size)
          for (int i = 0; i < output_vec_size; ++i) {
            value[i] = ops.translate_idx(value[i], base_idx);
          }
        }

        if (acc == nullptr) {
          if (accumulate) {
            value =
                accumulate_in_output<output_vec_size, can_accumulate_in_output>(
                    out, value);
          }
          if (final_output) {
            set_results_to_output<output_vec_size>(value, base_offsets);
          } else {
#pragma unroll(output_vec_size)
            for (int i = 0; i < output_vec_size; ++i) {
              *(out[i]) = get_accumulated_output<can_accumulate_in_output>(
                  out[i], value[i]);
            }
          }
        } else {
          if (accumulate) {
#pragma unroll(output_vec_size)
            for (int i = 0; i < output_vec_size; ++i) {
              value[i] = ops.combine((*acc)[i], value[i]);
            }
          }
          if (final_output) {
            set_results_to_output<output_vec_size>(value, base_offsets);
          } else {
            *acc = value;
          }
        }
      }
    }
    return value;
  }
};

template <typename R>
static void launch_reduce_kernel(
    const ReduceConfig& config,
    const R& reduction) {
  size_t shared_memory = config.slm_sz();
  switch (config.output_vec_size) {
    case 4: {
      sycl_kernel_submit<reduce_kernel<4, R>>(
          config.global_sz(),
          config.group_sz(),
          getCurrentXPUStream(),
          shared_memory,
          reduction);
      break;
    }
    case 2: {
      sycl_kernel_submit<reduce_kernel<2, R>>(
          config.global_sz(),
          config.group_sz(),
          getCurrentXPUStream(),
          shared_memory,
          reduction);
      break;
    }
    default: {
      sycl_kernel_submit<reduce_kernel<1, R>>(
          config.global_sz(),
          config.group_sz(),
          getCurrentXPUStream(),
          shared_memory,
          reduction);
      break;
    }
  }
}

class AccumulationBuffer {
 public:
  AccumulationBuffer() = default;
  AccumulationBuffer(
      size_t acc_t_size,
      size_t out_t_size,
      char* out_ptr,
      int64_t size)
      : out_ptr_(out_ptr) {
    if (out_t_size >= acc_t_size) {
      // reusing output buffer for accumulation.
      acc_ptr_ = out_ptr;
      numerator_ = 1;
      denominator_ = 1;
    } else {
      buffer_ = c10::GetAllocator(kXPU)->allocate(size);
      acc_ptr_ = (char*)buffer_.get();
      numerator_ = acc_t_size;
      denominator_ = out_t_size;
      reduce_fraction(numerator_, denominator_);
    }
  }

  char* get_acc_slice(char* out_ptr) {
    return acc_ptr_ == nullptr
        ? nullptr
        : acc_ptr_ + ((out_ptr - out_ptr_) * numerator_ / denominator_);
  }

 private:
  char* acc_ptr_ = nullptr;
  char* out_ptr_ = nullptr;
  size_t numerator_;
  size_t denominator_;
  at::DataPtr buffer_;
};

inline constexpr int DEFAULT_OUTPUT_VEC_SIZE = 4;
template <typename scalar_t, int vt1>
int get_output_vec_size(at::TensorIterator& iter) {
  int vec_size = DEFAULT_OUTPUT_VEC_SIZE;
  auto update_vec_size = [&vec_size](uint64_t n) {
    while (n % vec_size != 0) {
      vec_size /= 2;
    }
  };

  uint64_t base_address =
      reinterpret_cast<uint64_t>(iter.data_ptr(iter.noutputs())) /
      sizeof(scalar_t);
  update_vec_size(base_address);

  const int output_index = iter.num_reduce_dims();
  update_vec_size(iter.shape()[output_index]);

  int j = 0;
  for (auto i : iter.strides(iter.noutputs())) {
    if (j != output_index) {
      update_vec_size(i / sizeof(scalar_t));
    }
    j++;
  }
  return std::min(vec_size, vt1);
}

// A work-item's outputs are output_vec_size consecutive indices along output
// dim 0, starting at a multiple of output_vec_size, and get_output_vec_size
// makes output_vec_size divide that dim. So they form one aligned vector in
// memory iff output dim 0 is dense and every output row starts vector-aligned.
template <typename out_scalar_t>
bool can_vectorize_output_store(at::TensorIterator& iter, int output_vec_size) {
  if (output_vec_size == 1 || iter.noutputs() != 1) {
    return false;
  }
  const int64_t vec_bytes = sizeof(out_scalar_t) * output_vec_size;
  if (reinterpret_cast<uintptr_t>(iter.data_ptr(0)) % vec_bytes != 0) {
    return false;
  }
  const int output_index = iter.num_reduce_dims();
  const auto strides = iter.strides(0);
  if (strides[output_index] != (int64_t)sizeof(out_scalar_t)) {
    return false;
  }
  for (int dim = output_index + 1; dim < iter.ndim(); dim++) {
    if (iter.shape()[dim] > 1 && strides[dim] % vec_bytes != 0) {
      return false;
    }
  }
  return true;
}

struct ReduceKernelEmptyFunctor {
  char operator()() const {
    return 0;
  }
};

template <
    typename scalar_t,
    typename out_scalar_t,
    // register pressure controlled by input vec size
    int vt0 = 4,
    // register pressure controlled by output vec size
    int vt1 = DEFAULT_OUTPUT_VEC_SIZE,
    typename ops_t,
    typename ident_t = double>
inline void gpu_reduce_kernel(
    at::TensorIterator& iter,
    const ops_t& ops,
    ident_t ident = 0,
    AccumulationBuffer* acc_buf_ptr = nullptr,
    int64_t base_idx = 0) {
  TORCH_INTERNAL_ASSERT(
      iter.numel() > 0 && iter.ntensors() - iter.noutputs() == 1 &&
      iter.noutputs() >= 1);

  using traits = function_traits<decltype(&ops_t::reduce)>;
  using arg_t = typename traits::template arg<0>::type;

  // at::Half/at::ComplexHalf overflows easily as it's range is very small.
  // So when scalar_t and out_scalar_t are at::Half/at::ComplexHalf, we
  // set can_accumulate_in_output to False.
  static constexpr bool is_inp_out_type_half_or_chalf =
      (std::is_same_v<at::Half, scalar_t> &&
       std::is_same_v<at::Half, out_scalar_t>) ||
      (std::is_same_v<c10::complex<Half>, scalar_t> &&
       std::is_same_v<c10::complex<Half>, out_scalar_t>);
  // at::BFloat16 has lower precision and can lead to rounding errors.
  // So when scalar_t and out_scalar_t are at::BFloat16, we
  // set can_accumulate_in_output to False.
  static constexpr bool is_inp_out_type_bfloat16 =
      (std::is_same_v<at::BFloat16, scalar_t> &&
       std::is_same_v<at::BFloat16, out_scalar_t>);
  static constexpr bool can_accumulate_in_output =
      std::is_convertible_v<arg_t, out_scalar_t> &&
      !(is_inp_out_type_half_or_chalf || is_inp_out_type_bfloat16);

  bool can_use_32bit_indexing = iter.can_use_32bit_indexing();
  std::unique_ptr<AccumulationBuffer> owned_buf_ptr;

  // The acc_buf_ptr is a shared pointer. It is create at the first entrance
  // and resued by all recursive function calls.
  if (acc_buf_ptr == nullptr) {
    // acc_buf_ptr holds buffer used for accuulation amoung multiple sub_iter
    // when accumulation in output is not possible.
    if (!can_accumulate_in_output && !can_use_32bit_indexing) {
      int64_t output_memory_size = iter.element_size(0);
      for (int dim = 0; dim < iter.ndim(); dim++) {
        output_memory_size = std::max(
            output_memory_size, iter.shape()[dim] * iter.strides(0)[dim]);
      }
      output_memory_size /= iter.element_size(0); // iter.strides is in bytes
      owned_buf_ptr = std::make_unique<AccumulationBuffer>(
          sizeof(arg_t),
          sizeof(out_scalar_t),
          (char*)iter.data_ptr(0),
          output_memory_size * sizeof(arg_t));
    } else {
      owned_buf_ptr = std::make_unique<AccumulationBuffer>();
    }
    acc_buf_ptr = owned_buf_ptr.get();
  }

  if (!can_use_32bit_indexing) {
    for (auto& sub_iter : iter.with_32bit_indexing()) {
      int64_t sub_iter_base_idx = sub_iter.view_offsets()[0];

      gpu_reduce_kernel<scalar_t, out_scalar_t, vt0>(
          sub_iter, ops, ident, acc_buf_ptr, sub_iter_base_idx);
    }
    return;
  }

  static constexpr bool can_assign_project = std::is_assignable_v<
      out_scalar_t&,
      decltype(ops.project(std::declval<arg_t>()))>;
  if constexpr (can_assign_project) {
    const auto problem = detail::analyze_reduction(
        iter,
        sizeof(scalar_t),
        sizeof(out_scalar_t),
        sizeof(arg_t),
        can_assign_project,
        single_accumulator<ops_t>::value);
    const auto device = detail::query_reduction_device_info();
    const auto schedule = detail::select_schedule(problem, device);
    if (schedule != detail::ReductionSchedule::Generic) {
      const auto kernel_cfg =
          detail::configure_kernel(problem, schedule, device);
      detail::launch_specialized_reduction<scalar_t, out_scalar_t, arg_t>(
          iter, problem, schedule, kernel_cfg, ops, static_cast<arg_t>(ident));
      return;
    }
  }

  char* in_data = (char*)iter.data_ptr(iter.ntensors() - 1);
  char* out_data = (char*)iter.data_ptr(0);
  const auto noutputs = iter.noutputs();
  std::optional<char*> out_data_extra;
  if (noutputs > 1) {
    out_data_extra = (char*)iter.data_ptr(1);
  } else {
    out_data_extra = std::nullopt;
  }
  char* acc_data = acc_buf_ptr->get_acc_slice(out_data);

  // Start by assuming that each thread handles a single output and all
  // the inputs for that output.
  int64_t num_outputs = iter.num_output_elements();
  int64_t inputs_per_output = iter.numel() / num_outputs;
  int input_index = iter.ntensors() - 1;

  auto config = ReduceConfig(sizeof(arg_t), num_outputs, inputs_per_output);

  int64_t dim0;
  int64_t dim1;
  int64_t fastest_moving_stride;
  bool reduction_on_fastest_striding_dimension;

  if (iter.ndim() > 0) {
    // Adjust group size to map group width to fastest changing dimension of
    // the input tensor. This grants the best possible memory accessing
    // pattern, given that for non-contiguous tensor with space in between, we
    // cannot have perfect memory coalescing.
    reduction_on_fastest_striding_dimension =
        (iter.num_reduce_dims() == iter.ndim()) ||
        (iter.strides(/*arg=*/input_index)[0] <
         iter.strides(/*arg=*/input_index)[iter.num_reduce_dims()]);
    // Notice that dim0 & dim1 does NOT guarantee any launch configuration
    // here! dim0 & dim1 are more like the upper bound of the group dimension.
    // The actual launch config and reduction scheme is determined by setting
    // values to 'config.input_mult' and 'config.output_mult'. We try to max
    // out dim1 so that we have enough threads per CTA to deliver performance
    // for larger problem size.
    if (reduction_on_fastest_striding_dimension) {
      // Map group.x to the fastest reducing dimension. It implies:
      //   1. group_x_reduce is required.
      //   2. group.y now max out to num_outputs.
      dim0 = inputs_per_output;
      dim1 = num_outputs;
      fastest_moving_stride = iter.strides(/*arg=*/input_index)[0];
    } else {
      // Map group.x to the fastest non reducing dimension. It implies:
      //   1. group_x_reduce is turned off.
      //   2. group.y now max out to inputs_per_output.
      dim0 = num_outputs;
      dim1 = inputs_per_output;
      fastest_moving_stride =
          iter.strides(/*arg=*/input_index)[iter.num_reduce_dims()];
    }
  } else {
    reduction_on_fastest_striding_dimension = true;
    fastest_moving_stride = sizeof(scalar_t);
    dim0 = 1;
    dim1 = 1;
  }

  // We do vectorization to gain better memory access, there are two cases
  // which we call "vectorize along input" and "vectorize along output". Note
  // that the "input/output" here does not mean we are vectorizing load/store
  // instructions. We always only vectorize load instructions.
  //
  // Case 1: "vectorize along input"
  // This case happens when we are reducing along fastest moving dimension. In
  // such case, WIs with the same dim0 works on the same reduction
  // cooperatively and will produce results for the same output. In such case,
  // values in each loaded vector always correspond to the same output.
  //
  // Case 2: "vectorize along output"
  // This case happens when the fastest moving dimension is not the dimension
  // of reduction. In such case, WIs with different dim1 are independent and
  // will produce results for different outputs. In such case, values in each
  // loaded vector always correspond to different outputs.
  if (fastest_moving_stride == sizeof(scalar_t)) {
    auto vec_size = at::native::memory::can_vectorize_up_to<scalar_t>(in_data);
    if (reduction_on_fastest_striding_dimension && dim0 > 128 &&
        iter.num_reduce_dims() == 1 && vt0 >= vec_size / 2) {
      // Case 1: "vectorize along input"
      // Note that if vt0 < ReduceConfig::vec_size, then this means the
      // register pressure could be high, in such case, we should avoid
      // vectorization.
      config.vectorize_input = true;
      config.input_vec_size = vec_size;
    } else if (!reduction_on_fastest_striding_dimension) {
      // Case 2: "vectorize along output"
      config.output_vec_size = get_output_vec_size<scalar_t, vt1>(iter);
      config.explicit_vectorize_output =
          can_vectorize_output_store<out_scalar_t>(
              iter, config.output_vec_size);
      dim0 /= config.output_vec_size;
    }
  }

  // Adjust group_width and group_height
  // Mapping to launch_reduce_kernel
  using R = ReduceOp<scalar_t, ops_t, uint32_t, out_scalar_t, vt0>;
  switch (config.output_vec_size) {
    case 4: {
      config.set_group_dimension<scalar_t, reduce_kernel<4, R>>(dim0, dim1);
      break;
    }
    case 2: {
      config.set_group_dimension<scalar_t, reduce_kernel<2, R>>(dim0, dim1);
      break;
    }
    default: {
      config.set_group_dimension<scalar_t, reduce_kernel<1, R>>(dim0, dim1);
      break;
    }
  }

  int group_width = config.group_width;
  int group_height = config.group_height;

  if (iter.ndim() == 0 || reduction_on_fastest_striding_dimension) {
    // Split the input across lanes if the input is contiguous in the reduced
    // dimension. This will require reduction between WIs using SG
    // shuffle instructions and shared memory (if group_width > SGSize).
    config.input_mult[0] = config.split_input(group_width);
  } else {
    // Otherwise split the output across lanes in a SG.
    config.output_mult[0] = config.split_output(group_width);
  }

  // XXX: Avoid all WIs in a work group contributes on one output. If so,
  // It is inefficient to store output, each work group stores only one
  // output. It is not friendly to collapse memory request in an EU.
  if (config.values_per_item() >= group_height * 16 ||
      config.values_per_item() >= 512) {
    // Divide the input across SGs in a work group, if that leaves at least
    // 16 elements to be summed by each WI. This will require inter-SG
    // reduction using shared memory.
    config.input_mult[1] = config.split_input(group_height);
  } else {
    // Otherwise, each SG handles a separate output.
    config.output_mult[1] = config.split_output(group_height);
  }

  // We are finding a general rountine to work out target max WI number on dev
  // And now we use catch-all configuration
  constexpr int min_values_per_item = 16;
  constexpr int max_values_per_item = 256;

  const int64_t target_group_range =
      at::xpu::getDeviceMaxWorkItems() / (group_height * group_width);
  // outputs after spliting to work group
  int reset_output = config.n_groups()[1];
  if (config.input_mult[1] != 0 &&
      config.values_per_item() >= max_values_per_item &&
      reset_output <= target_group_range) {
    // Divide the input across work-groups if the amount of work per-item
    // is large enough and the size of the output is small enough. This will
    // require a reduction using global memory.
    // If we decide to split input across groups, as long as we can get enough
    // number of groups ('target_group_range') to balance SS, we should still
    // make the number of values per item large for best performance.
    auto groups_per_output1 = div_up(target_group_range, reset_output);
    auto groups_per_output2 =
        div_up(config.values_per_item(), min_values_per_item);
    auto groups_per_output3 =
        div_up(config.values_per_item(), max_values_per_item);
    // We want the minimum of groups_per_output1 and groups_per_output2, so
    // that each WI can have a large number of values to deal with. But we
    // don't want values_per_item to be larger than max_values_per_item
    config.groups_per_output = std::max(
        std::min(groups_per_output1, groups_per_output2), groups_per_output3);
    if (config.groups_per_output > 1) {
      config.input_mult[2] = config.split_input(config.groups_per_output);
    }
  }

  Tensor buffer;
  Tensor semaphores;
  if (config.should_global_reduce()) {
    // auto allocator = c10::xpu::XPUCachingAllocator::get();
    buffer = at::empty(
        config.global_memory_size(),
        at::TensorOptions().dtype(kChar).device(kXPU));
    semaphores = at::empty(
        config.semaphore_size(), at::TensorOptions().dtype(kChar).device(kXPU));
    at::detail::Array<char*, 1> data;
    data[0] = (char*)semaphores.data_ptr();
    ReduceKernelEmptyFunctor fn;
    int vec_size = at::native::memory::can_vectorize_up_to<decltype(fn)>(data);
    auto ic = TrivialOffsetCalculator<traits::arity>();
    launch_vectorized_kernel(config.semaphore_size(), fn, data, ic, vec_size);
  }

  TORCH_INTERNAL_ASSERT(can_use_32bit_indexing);
  auto output_calc = make_output_calculator<uint32_t>(iter);
  auto input_calc = make_input_calculator<uint32_t>(iter);
  auto reduce =
      R(ops,
        config,
        input_calc,
        output_calc,
        in_data,
        out_data,
        out_data_extra,
        acc_data,
        buffer.defined() ? (void*)buffer.data_ptr() : nullptr,
        buffer.defined() ? (int*)semaphores.data_ptr() : nullptr,
        ident,
        noutputs,
        base_idx);
  reduce.accumulate = iter.should_accumulate();
  reduce.final_output = iter.is_final_output();

  launch_reduce_kernel(config, reduce);
}

} // namespace xpu
} // namespace native
} // namespace at
